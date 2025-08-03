import streamlit as st
import os
import tempfile
import shutil
from PIL import Image
import cv2
import numpy as np
import logging
import io
import base64
import re
import httpx

# Import necessary libraries for OpenAI (Gemma 3)
import openai

# Import for OWL-ViT
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import torch

# --- Set Streamlit Page Configuration ---
st.set_page_config(layout="wide", page_title="视频认知迭代跟踪系统")

# --- Logging Setup ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Configuration ---
LM_STUDIO_API_BASE = os.getenv("LM_STUDIO_API_BASE", "http://localhost:1234/v1")
LM_STUDIO_CHAT_MODEL_NAME = os.getenv("LM_STUDIO_CHAT_MODEL_NAME", "google/gemma-3-27b")
ASPECT_RATIO_TOLERANCE = 0.15
ASPECT_RATIO_SMOOTHING_FACTOR = 0.2

# --- Model/Client Initialization ---
@st.cache_resource
def initialize_gemma_client_cached():
    try:
        client = openai.OpenAI(base_url=LM_STUDIO_API_BASE, api_key="lm-studio", http_client=httpx.Client(trust_env=False))
        return client
    except Exception as e:
        st.error(f"无法初始化 Gemma 3 客户端: {e}."); return None

@st.cache_resource
def initialize_owlvit_model_cached():
    try:
        processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
        model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
        return processor, model
    except Exception as e:
        st.error(f"无法加载 OWL-ViT 模型: {e}."); return None, None

# --- Helper Functions ---
def save_uploaded_file(uploaded_file):
    try:
        temp_dir = tempfile.mkdtemp()
        file_path = os.path.join(temp_dir, uploaded_file.name)
        with open(file_path, "wb") as f: f.write(uploaded_file.getbuffer())
        return file_path, temp_dir
    except Exception as e:
        st.error(f"保存上传文件时出错: {e}"); return None, None

def cleanup_temp_dir(temp_dir):
    if temp_dir and os.path.exists(temp_dir): shutil.rmtree(temp_dir)

def pil_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO(); image.save(buffered, format="JPEG"); return base64.b64encode(buffered.getvalue()).decode('utf-8')

def extract_all_frames_for_processing(video_path: str, interval_ms: int):
    frames = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): st.error(f"无法打开视频文件: {video_path}"); return frames
    
    total_video_duration_ms = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS) * 1000)
    
    current_time_ms = 0
    while current_time_ms <= total_video_duration_ms:
        cap.set(cv2.CAP_PROP_POS_MSEC, current_time_ms)
        ret, frame = cap.read()
        if not ret:
            break
        
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames.append({'image': pil_image, 'time_ms': current_time_ms})
        
        current_time_ms += interval_ms
        
    cap.release()
    return frames

def draw_box(image, box, label, score):
    vis_img = np.array(image.copy());
    if not box: return Image.fromarray(vis_img)
    x1, y1, x2, y2 = map(int, box); cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 255), 2)
    cv2.putText(vis_img, f"{label} {score:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2); return Image.fromarray(vis_img)

# --- Core Logic Functions ---
def detect_with_owlvit(image: Image.Image, owlvit_processor, owlvit_model, texts: list[str], target_aspect_ratio: float | None, score_threshold: float = 0.1):
    if not owlvit_processor or not owlvit_model: return None, 0.0, ""
    try:
        # Truncate text input to avoid RuntimeError: The size of tensor a (X) must match the size of tensor b (16)
        # OWL-ViT's text encoder has a max sequence length, often 16 or 32.
        # We'll truncate to 16 for safety.
        truncated_texts = [text[:16] for text in texts] # Simple truncation

        inputs = owlvit_processor(text=truncated_texts, images=image, return_tensors="pt"); outputs = owlvit_model(**inputs)
        target_sizes = torch.Tensor([image.size[::-1]]); results = owlvit_processor.post_process_object_detection(outputs=outputs, target_sizes=target_sizes, threshold=score_threshold)
        i = 0; valid_candidates = []
        for box, score, label_idx in zip(results[i]["boxes"], results[i]["scores"], results[i]["labels"]):
            box_w, box_h = box[2] - box[0], box[3] - box[1]
            if box_h == 0: continue
            current_aspect_ratio = box_w / box_h
            if target_aspect_ratio is None or abs(current_aspect_ratio - target_aspect_ratio) / target_aspect_ratio < ASPECT_RATIO_TOLERANCE:
                valid_candidates.append({"box": box.tolist(), "score": score.item(), "label": texts[label_idx.item()]})
        if not valid_candidates: return None, 0.0, ""
        best_candidate = max(valid_candidates, key=lambda x: x["score"])
        return best_candidate["box"], best_candidate["score"], best_candidate["label"]
    except Exception as e:
        logging.error(f"OWL-ViT 检测失败: {e}", exc_info=True); return None, 0.0, ""

def get_gemma_feedback_for_iteration(current_image_with_box: Image.Image, prev_image_with_box: Image.Image | None, gemma_client, cumulative_summary: str | None):
    if not gemma_client: return "Gemma 3 客户端未加载。"
    content = []
    summary_prompt = f"这是你到目前为止的分析总结：\n---\n{cumulative_summary}\n---\n\n" if cumulative_summary else ""
    if prev_image_with_box:
        prompt_text = (f"{summary_prompt}你是一位视频内容审核专家。你的任务是分析一个**固定位置的播放设备**的检测结果。\n"
                       "请对比这两张图片，并结合你的历史总结，判断‘当前’的检测框是否是‘上一帧’检测框的一个合理延续。**记住，这是一个固定设备，它的位置、形状和大小不应发生剧烈变化。**\n"
                       "如果它是一个好的延续，请回复‘检测结果准确’。如果不是，请**严格根据图片中的视觉信息**，结合两张图的差异，给出明确的修改意见。**不要猜测或添加图片中不存在的信息。**")
        content.extend([{"type": "text", "text": prompt_text}, 
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pil_to_base64(prev_image_with_box)}"}},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pil_to_base64(current_image_with_box)}"}}])
    else:
        prompt_text = "你是一位视频内容审核专家。这是视频的第一帧。请**严格根据图片中的视觉信息**，仔细检查图片上的边框是否准确地框定了目标物体。如果结果很好，请回复‘检测结果准确’。否则，请提供清晰的修改意见。**不要猜测或添加图片中不存在的信息。**"
        content.extend([{"type": "text", "text": prompt_text}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pil_to_base64(current_image_with_box)}"}}])
    messages = [{"role": "user", "content": content}]
    try:
        chat_completion = gemma_client.chat.completions.create(model=LM_STUDIO_CHAT_MODEL_NAME, messages=messages, max_tokens=300, temperature=0.0) # Set temperature to 0 for fact-based output
        return chat_completion.choices[0].message.content.strip()
    except Exception as e:
        logging.error(f"Gemma 3 API 调用失败: {e}", exc_info=True); return f"Gemma 3 API 调用失败: {e}"

def update_gemma_summary(prev_summary: str | None, new_confirmed_image: Image.Image, gemma_client):
    if not gemma_client: return prev_summary
    prev_summary_prompt = f"你之前的分析总结是：\n---\n{prev_summary}\n---\n\n" if prev_summary else "这是视频的第一帧。\n"
    prompt = (f"{prev_summary_prompt}" 
              "你的任务是**严格根据**这张新确认的帧，更新你的分析总结。\n"
              "1. **审视**你之前的总结。\n"
              "2. **提取**新帧画面中所有**可见的文字和关键视觉元素**。\n"
              "3. **生成一份新的事实清单**，取代你的旧总结。**此清单只能包含图片中明确可见的事实，严禁任何形式的猜测、推理或补充图片外的信息。** 例如，如果你看到‘生日快乐’和‘白石羽’，就记录下来，但不要猜测它们的关系。")
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{pil_to_base64(new_confirmed_image)}"}}]}]
    try:
        chat_completion = gemma_client.chat.completions.create(model=LM_STUDIO_CHAT_MODEL_NAME, messages=messages, max_tokens=200, temperature=0.0) # Set temperature to 0 for fact-based output
        return chat_completion.choices[0].message.content.strip()
    except Exception as e:
        logging.error(f"Gemma 3 总结更新失败: {e}", exc_info=True); return prev_summary

def iterative_detection_process(current_image: Image.Image, owlvit_processor, owlvit_model, gemma_client, initial_query: str, last_known_box: list | None, target_aspect_ratio: float | None, last_successful_image: Image.Image | None, cumulative_summary: str | None, frame_index: int, save_cropped_images_dir: str | None):
    st.markdown("--- ")
    final_box = None
    search_image, roi_offset = current_image, (0, 0)
    if last_known_box:
        st.write("*使用上一帧结果，在聚焦区域 (ROI) 内搜索...*")
        x1, y1, x2, y2 = [int(c) for c in last_known_box]; padding = 50
        roi_x1, roi_y1 = max(0, x1 - padding), max(0, y1 - padding); roi_x2, roi_y2 = min(current_image.width, x2 + padding), min(current_image.height, y2 + padding)
        search_image = current_image.crop((roi_x1, roi_y1, roi_x2, roi_y2)); roi_offset = (roi_x1, roi_y1)

    for i in range(4):
        # --- LOGIC FIRST ---
        box, score, label, image_with_box, feedback = None, 0.0, "", None, ""
        
        # 1. Detection
        if i == 0:
            box, score, label = detect_with_owlvit(search_image, owlvit_processor, owlvit_model, [initial_query], target_aspect_ratio)
            if not box and (last_known_box or target_aspect_ratio):
                search_image, roi_offset = current_image, (0, 0)
                box, score, label = detect_with_owlvit(search_image, owlvit_processor, owlvit_model, [initial_query], None)
        else:
            box, score, label = detect_with_owlvit(current_image, owlvit_processor, owlvit_model, [initial_query], target_aspect_ratio)
        
        if box:
            if roi_offset != (0, 0) and i == 0: box = [box[0] + roi_offset[0], box[1] + roi_offset[1], box[2] + roi_offset[0], box[3] + roi_offset[1]]
            final_box = box
        
        # 2. Drawing
        image_with_box = draw_box(current_image, final_box, label if final_box else "", score if final_box else 0.0)

        # 3. Get Gemma Feedback
        if not final_box:
            feedback = "未检测到任何物体，无法提交审核。"
        else:
            feedback = get_gemma_feedback_for_iteration(image_with_box, last_successful_image, gemma_client, cumulative_summary)

        # --- PRESENTATION SECOND ---
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"**迭代 {i}**")
            if i == 0: st.markdown("**1. OWL-ViT 检测**")
            else: st.markdown("**1. OWL-ViT 调整**")
            st.image(image_with_box, caption=f"第 {i} 轮检测")
        with col2:
            st.markdown("**2. Gemma 3 上下文审核**")
            st.info(f"**Gemma 3 反馈:** {feedback}")

        # 4. Check for exit condition
        if "准确" in feedback or "perfect" in feedback.lower() or "correct" in feedback.lower():
            # Save and display the cropped image
            cropped_pil_image = None
            if final_box:
                x1, y1, x2, y2 = map(int, final_box)
                if x2 > x1 and y2 > y1:
                    cropped_pil_image = current_image.crop((x1, y1, x2, y2))
                    if save_cropped_images_dir:
                        cropped_filename = f"frame_{frame_index}_final.jpg"
                        cropped_filepath = os.path.join(save_cropped_images_dir, cropped_filename)
                        cropped_pil_image.save(cropped_filepath)
                        st.success(f"✅ 已保存最终确认的屏幕图像: {cropped_filename}")
                    st.image(cropped_pil_image, caption=f"帧 {frame_index} 裁剪后的屏幕内容", use_column_width=True)
            st.success("Gemma 3 确认结果准确。此帧处理完成。")
            return final_box, image_with_box
        if i == 3:
            # If max iterations reached, save and display the last best box
            cropped_pil_image = None
            if final_box:
                x1, y1, x2, y2 = map(int, final_box)
                if x2 > x1 and y2 > y1:
                    cropped_pil_image = current_image.crop((x1, y1, x2, y2))
                    if save_cropped_images_dir:
                        cropped_filename = f"frame_{frame_index}_last_best.jpg"
                        cropped_filepath = os.path.join(save_cropped_images_dir, cropped_filename)
                        cropped_pil_image.save(cropped_filepath)
                    st.image(cropped_pil_image, caption=f"帧 {frame_index} 裁剪后的屏幕内容 (最终迭代)", use_column_width=True)
            st.warning("已达到最大迭代次数。使用当前最佳结果。")
            return final_box, image_with_box
        if not final_box: return None, None # Exit if nothing was ever found

    # If loop finishes without Gemma confirming, save and display the last best box
    cropped_pil_image = None
    if final_box:
        x1, y1, x2, y2 = map(int, final_box)
        if x2 > x1 and y2 > y1:
            cropped_pil_image = current_image.crop((x1, y1, x2, y2))
            if save_cropped_images_dir:
                cropped_filename = f"frame_{frame_index}_last_best.jpg"
                cropped_filepath = os.path.join(save_cropped_images_dir, cropped_filename)
            st.image(cropped_pil_image, caption=f"帧 {frame_index} 裁剪后的屏幕内容 (未确认)", use_column_width=True)
    return final_box, image_with_box if final_box else None

# --- Main Application ---
def app():
    st.title("📹 视频认知迭代跟踪系统 (V5.3 - 智能裁剪版)")
    st.markdown("**增强版**: Gemma的认知被严格约束，只输出**事实清单**，杜绝幻觉。系统将通过**贝叶斯式**的优化与判断，实现高度可靠和智能的跟踪。**新增功能：自动裁剪并保存检测到的视频播放区域图片，并在前端实时显示。同时支持检测帧与裁剪帧分离。**")

    gemma_client = initialize_gemma_client_cached(); owlvit_processor, owlvit_model = initialize_owlvit_model_cached()
    uploaded_file = st.file_uploader("选择视频文件", type=["mp4", "mov", "avi"])

    if uploaded_file:
        temp_video_path, temp_dir = save_uploaded_file(uploaded_file)
        if not temp_video_path: return
        
        with st.sidebar:
            st.header("分析参数")
            detection_interval_ms = st.slider("检测帧间隔 (ms)", 500, 10000, 2000, 100, help="每隔多少毫秒进行一次完整的OWL-ViT+Gemma检测。")
            cropping_interval_ms = st.slider("裁剪帧间隔 (ms)", 100, 1000, 200, 50, help="在两次完整检测之间，以更小的间隔裁剪屏幕内容。值越小，裁剪的帧越多。")
            owlvit_query = st.text_input("检测目标 (例如: a screen, a television)", "a screen")
            analyze_button = st.button("开始分析", use_container_width=True)

        if analyze_button:
            if not all([gemma_client, owlvit_processor, owlvit_model, owlvit_query]):
                st.error("模型或查询文本未准备好!"); cleanup_temp_dir(temp_dir); return
            
            # Extract all frames based on cropping_interval_ms
            all_frames_data = extract_all_frames_for_processing(temp_video_path, cropping_interval_ms)
            if not all_frames_data: st.warning("未能从视频中抽取任何帧。"); cleanup_temp_dir(temp_dir); return

            st.info(f"已抽取 {len(all_frames_data)} 帧进行处理。")
            overall_progress_text = st.empty()
            overall_progress_bar = st.progress(0)

            # 创建用于保存裁剪图片的临时目录
            cropped_images_save_dir = tempfile.mkdtemp(prefix="cropped_screens_")
            st.success(f"裁剪后的屏幕图片将保存到: {cropped_images_save_dir}")

            last_known_box, learned_aspect_ratio, last_successful_image, gemma_summary = None, None, None, None
            
            # Keep track of the last time a full detection was performed
            last_detection_time_ms = -detection_interval_ms # Initialize to ensure first frame is a detection frame

            for i, frame_data in enumerate(all_frames_data):
                current_frame_time_ms = frame_data['time_ms']
                original_image = frame_data['image']

                overall_progress_text.text(f"正在处理总进度: {i+1}/{len(all_frames_data)} 帧 (时间: {current_frame_time_ms}ms)")
                overall_progress_bar.progress((i + 1) / len(all_frames_data))

                # Determine if this is a key frame for full detection
                is_key_frame = (current_frame_time_ms >= last_detection_time_ms + detection_interval_ms) or (i == 0)

                if is_key_frame:
                    st.markdown(f"--- \n\n## 关键帧 {i+1} (时间: {current_frame_time_ms}ms)")
                    st.image(original_image, caption="当前处理的原始关键帧")
                    if learned_aspect_ratio: st.write(f"*当前基准长宽比 (信念): {learned_aspect_ratio:.2f}*")

                    final_box_for_frame, final_image_for_frame = iterative_detection_process(
                        current_image=original_image, 
                        owlvit_processor=owlvit_processor, 
                        owlvit_model=owlvit_model, 
                        gemma_client=gemma_client, 
                        initial_query=owlvit_query, 
                        last_known_box=last_known_box, 
                        target_aspect_ratio=learned_aspect_ratio, 
                        last_successful_image=last_successful_image, 
                        cumulative_summary=gemma_summary,
                        frame_index=i+1, 
                        save_cropped_images_dir=cropped_images_save_dir
                    )

                    if final_box_for_frame:
                        last_known_box, last_successful_image = final_box_for_frame, final_image_for_frame
                        w, h = final_box_for_frame[2] - final_box_for_frame[0], final_box_for_frame[3] - final_box_for_frame[1]
                        if h > 0:
                            current_aspect_ratio = w / h
                            if learned_aspect_ratio is None:
                                learned_aspect_ratio = current_aspect_ratio
                                st.info(f"✅ **已建立初始信念:** 基准长宽比设为 **{learned_aspect_ratio:.2f}**")
                            else:
                                old_ratio = learned_aspect_ratio
                                learned_aspect_ratio = (ASPECT_RATIO_SMOOTHING_FACTOR * current_aspect_ratio) + ((1 - ASPECT_RATIO_SMOOTHING_FACTOR) * old_ratio)
                                st.info(f"✅ **信念已更新:** 基准长宽比从 {old_ratio:.2f} 平滑优化为 **{learned_aspect_ratio:.2f}**")

                        gemma_summary = update_gemma_summary(gemma_summary, final_image_for_frame, gemma_client)
                        st.info(f"🧠 **Gemma的事实清单:** {gemma_summary}")
                    else:
                        st.warning(f"关键帧 {i+1} 未能最终确定边界框，后续帧将进行无约束裁剪。")
                        last_known_box = None # Reset context if key frame detection fails

                    last_detection_time_ms = current_frame_time_ms # Update last detection time

                else: # This is an intermediate frame
                    st.markdown(f"--- \n\n## 中间帧 {i+1} (时间: {current_frame_time_ms}ms)")
                    st.image(original_image, caption="当前处理的原始中间帧")
                    if last_known_box:
                        st.write(f"*使用上一关键帧的检测结果进行裁剪。*")
                        x1, y1, x2, y2 = map(int, last_known_box)
                        if x2 > x1 and y2 > y1:
                            cropped_pil_image = original_image.crop((x1, y1, x2, y2))
                            cropped_filename = f"frame_{i+1}_intermediate_cropped_at_{current_frame_time_ms}ms.jpg"
                            cropped_filepath = os.path.join(cropped_images_save_dir, cropped_filename)
                            cropped_pil_image.save(cropped_filepath)
                            st.image(cropped_pil_image, caption=f"中间帧 {current_frame_time_ms}ms 裁剪内容", use_column_width=True)
                        else:
                            st.warning(f"中间帧 {current_frame_time_ms}ms 无法裁剪，因为 last_known_box 无效。")
                    else:
                        st.warning(f"中间帧 {current_frame_time_ms}ms 未能裁剪，因为没有可用的 last_known_box。")

            st.success("视频分析全部完成！"); 
            st.info(f"所有裁剪后的屏幕图片已保存到: {cropped_images_save_dir}")
            cleanup_temp_dir(temp_dir) # 清理原始视频的临时目录

if __name__ == "__main__":
    app()