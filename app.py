import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import streamlit as st
import tf_keras as keras
from PIL import Image, ImageOps
import numpy as np

# إعدادات الصفحة
st.set_page_config(page_title="تصنيف النفايات بالذكاء الاصطناعي", page_icon="♻️", layout="centered")

# العنوان والوصف
st.title("♻️ نظام فرز النفايات الذكي")
st.write("ارفع صورة أو التقطها بالكاميرا ليتعرف الذكاء الاصطناعي على نوع المخلفات بدقة.")

# تحديد مسار المجلد الحالي تلقائياً
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "keras_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "labels.txt")

# تحميل الموديل وملف التصنيفات
@st.cache_resource
def load_my_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        raise FileNotFoundError(f"ملف keras_model.h5 أو labels.txt غير موجود في المسار: {BASE_DIR}")
    
    model = keras.models.load_model(MODEL_PATH, compile=False)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        class_names = f.readlines()
    return model, class_names

try:
    model, class_names = load_my_model()
except Exception as e:
    st.error(f"⚠️ حدث خطأ أثناء تحميل الموديل: {e}")
    st.stop()

# خيارات إدخال الصورة (رفع ملف أو كاميرا)
option = st.radio("اختر طريقة إدخال الصورة:", ("📁 رفع صورة من الجهاز", "📷 التصوير بالكاميرا"), horizontal=True)

image_file = None
if option == "📁 رفع صورة من الجهاز":
    image_file = st.file_uploader("اختر صورة...", type=["jpg", "jpeg", "png"])
else:
    image_file = st.camera_input("التقط صورة للمخلفات")

# معالجة الصورة والتنبؤ
if image_file is not None:
    image = Image.open(image_file).convert("RGB")
    st.image(image, caption="الصورة المدخلة", use_container_width=True)
    
    with st.spinner("جاري تحليل الصورة..."):
        size = (224, 224)
        image_resized = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
        image_array = np.asarray(image_resized)
        
        normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
        data = np.ndarray(shape=(1, 224, 224, 3), dtype=np.float32)
        data[0] = normalized_image_array
        
        prediction = model.predict(data)
        index = np.argmax(prediction)
        raw_class_name = class_names[index].strip()
        confidence_score = prediction[0][index] * 100

        clean_name = " ".join(raw_class_name.split(" ")[1:]) if raw_class_name[0].isdigit() else raw_class_name

    st.divider()
    st.subheader("🔍 نتيجة التحليل:")

    # تخصيص الرسائل والألوان حسب التصنيفات الستة
    if "Metal" in clean_name:
        st.success(f"🥫 **معدن قابل لإعادة التدوير ({clean_name})**")
        st.info("💡 **التوجيه:** يُرجى وضعها في سلة إعادة تدوير **المعادن** (مثل علب الكانز والألومنيوم).")
        
    elif "Plastic" in clean_name:
        st.success(f"🧴 **بلاستيك قابل لإعادة التدوير ({clean_name})**")
        st.info("💡 **التوجيه:** يُرجى تفريغها من السوائل ووضعها في سلة إعادة تدوير **البلاستيك**.")
        
    elif "Paper" in clean_name:
        st.success(f"📄 **ورق قابل لإعادة التدوير ({clean_name})**")
        st.info("💡 **التوجيه:** تأكد أنه جاف ونظيف وضعه في سلة إعادة تدوير **الورق والكرتون**.")

    elif "Organic" in clean_name:
        st.success(f"🌱 **نفايات عضوية قابلة للتدوير ({clean_name})**")
        st.info("💡 **التوجيه:** تُستخدم لصنع السماد العضوي (الكمبوست)، يُرجى وضعها في سلة **المخلفات العضوية**.")

    elif "Hazardous" in clean_name:
        st.warning(f"☣️ **نفايات خطرة قابلة للتدوير/المعالجة الخاصة ({clean_name})**")
        st.error("🚨 **تنبيه هام:** هذه المخلفات (مثل البطاريات أو الإلكترونيات) تحتاج لمعاملة آمنة؛ يُرجى وضعها في **سلة النفايات الخطرة** وعدم خلطها بالنفايات العادية.")
        
    elif "Unrecyclable" in clean_name:
        st.error(f"🗑️ **نفايات غير قابلة لإعادة التدوير ({clean_name})**")
        st.warning("⚠️ **التوجيه:** هذه المخلفات لا يُعاد تدويرها، يُرجى رميها في سلة **النفايات العامة**.")
        
    else:
        st.write(f"**التصنيف:** {clean_name}")

    # عرض نسبة الثقة كشريط تقدم
    st.write(f"**نسبة تأكد الذكاء الاصطناعي:** `{confidence_score:.1f}%`")
    st.progress(int(confidence_score))
st.link_button("📍 أقرب نقطة تدوير", "https://www.google.com/maps/search/?api=1&query=recycling+center")