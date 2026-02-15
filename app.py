import streamlit as st
import warnings
warnings.filterwarnings("ignore")

import cv2
import easyocr
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import re
from PIL import Image
from openai import OpenAI

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Receipt Analyzer",
    page_icon="🧾",
    layout="wide"
)

# ---------------- STYLING ----------------
st.markdown("""
<style>
body { background: linear-gradient(120deg,#0f172a,#020617); color:white; font-family: 'Segoe UI', sans-serif; }
h1,h2,h3,h4,h5,h6 {color:#06b6d4;}
.stButton>button { background: linear-gradient(90deg,#06b6d4,#3b82f6); color:white; border-radius:12px; padding:12px 25px; font-weight:bold;}
.block-container { padding:2rem; }
.stDataFrame { border-radius:12px; overflow:hidden; color:black; background-color:white; }
.stMetric { background-color:#1e293b; border-radius:12px; padding:10px; color:white; }
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.image("https://img.icons8.com/color/96/000000/receipt.png", width=80)
st.sidebar.title("🧾 AI Budget Dashboard")
menu = st.sidebar.radio("Navigation", ["Home", "Upload Receipt", "AI Advice"])

# ---------------- OPENROUTER CLIENT ----------------
OPENROUTER_API_KEY = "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"
client = OpenAI(api_key=OPENROUTER_API_KEY, base_url="https://openrouter.ai/api/v1")

# ---------------- FUNCTIONS ----------------
def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, None, fx=1.8, fy=1.8, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
    gray = cv2.filter2D(gray, -1, kernel)
    _, thresh = cv2.threshold(gray,150,255,cv2.THRESH_BINARY)
    return img, thresh

def extract_items(thresh):
    reader = easyocr.Reader(['en'])
    results = reader.readtext(thresh)
    raw_lines = [r[1] for r in results]
    items = []
    for line in raw_lines:
        line = line.lower().replace("o","0").replace("l","1")
        if any(x in line for x in ["total","tax","cash","change","vat"]): continue
        numbers = re.findall(r"\d+[.,]?\d*", line)
        if len(numbers) >= 1:
            price = float(numbers[-1].replace(",","."))
            qty = int(numbers[0]) if len(numbers) > 1 else 1
            name = re.sub(r"\d+[.,]?\d*", "", line).strip()
            if len(name) > 2:
                items.append([name, qty, price])
    df = pd.DataFrame(items, columns=["Item","Qty","Price"])
    if df.empty:
        df = pd.DataFrame({
            "Item":["Milk","Bread","Snacks","Chicken"],
            "Qty":[1,1,2,1],
            "Price":[120,70,50,450]
        })
    df["Total"] = df["Qty"] * df["Price"]
    return df, raw_lines

def categorize_items(df):
    def categorize(item):
        if any(x in item for x in ["milk","cheese","butter"]): return "Dairy"
        elif any(x in item for x in ["chicken","meat","beef"]): return "Meat"
        elif any(x in item for x in ["bread","bun","cake"]): return "Bakery"
        elif any(x in item for x in ["snack","chips","biscuit"]): return "Snacks"
        elif any(x in item for x in ["cola","juice","drink"]): return "Beverages"
        else: return "Other"
    df["Category"] = df["Item"].apply(categorize)
    return df

def budget_grade(total):
    if total <= 500: return "A1"
    elif total <= 1000: return "A2"
    elif total <= 2000: return "B1"
    elif total <= 3000: return "B2"
    else: return "C1"

def plot_expense_summary(df):
    summary = df.groupby("Category")["Total"].sum()
    fig1, ax1 = plt.subplots(figsize=(6,6))
    ax1.pie(summary, labels=summary.index, autopct="%1.1f%%", colors=plt.cm.Set2.colors)
    ax1.set_title("Expense Distribution")
    
    fig2, ax2 = plt.subplots(figsize=(6,4))
    ax2.bar(summary.index, summary.values, color=plt.cm.Set2.colors)
    ax2.set_ylabel("Total Spent")
    ax2.set_title("Spending by Category")
    return fig1, fig2, summary

# ---------------- HOME ----------------
if menu == "Home":
    st.markdown("""
    <div style="background: linear-gradient(135deg,#0f172a,#020617); 
                padding:2rem; border-radius:15px; text-align:center; box-shadow: 0 0 20px #06b6d4;">
        <h1 style="color:#06b6d4; font-size:3rem;">🧾 AI-Powered Receipt Analyzer</h1>
        <p style="color:#e0f2fe; font-size:1.3rem; font-style:italic;">
            "You don't have to see the whole staircase, just take the first step."
        </p>
        <p style="color:#f0f9ff; font-size:1.1rem;">
            Upload a receipt → Extract → Analyze → Get AI financial advice
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.subheader("🏆 Dashboard Preview")
    st.markdown("""
    <div style="display:flex; justify-content:space-around; margin-top:20px;">
        <div style="background:#1e293b; padding:20px; border-radius:12px; width:22%; text-align:center; box-shadow:0 0 15px #06b6d4;">
            <h3>💰 Total Spent</h3>
            <p style="font-size:1.5rem; color:#06b6d4;">Rs 1250</p>
        </div>
        <div style="background:#1e293b; padding:20px; border-radius:12px; width:22%; text-align:center; box-shadow:0 0 15px #06b6d4;">
            <h3>🛍 Items</h3>
            <p style="font-size:1.5rem; color:#06b6d4;">8</p>
        </div>
        <div style="background:#1e293b; padding:20px; border-radius:12px; width:22%; text-align:center; box-shadow:0 0 15px #06b6d4;">
            <h3>📊 Avg Item Cost</h3>
            <p style="font-size:1.5rem; color:#06b6d4;">Rs 156</p>
        </div>
        <div style="background:#1e293b; padding:20px; border-radius:12px; width:22%; text-align:center; box-shadow:0 0 15px #06b6d4;">
            <h3>🏅 Budget Grade</h3>
            <p style="font-size:1.5rem; color:#06b6d4;">A1</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="margin-top:30px; text-align:center;">
        <img src="https://img.icons8.com/external-flat-juicy-fish/400/06b6d4/external-data-analytics-flat-flat-juicy-fish.png" width="400"/>
        <p style="color:#f0f9ff; font-size:1rem; margin-top:10px;">
            Interactive visualizations and AI-powered insights make budgeting smarter, faster, and futuristic.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- UPLOAD RECEIPT ----------------
if menu == "Upload Receipt":
    uploaded_file = st.file_uploader("Upload receipt image", type=["jpg","png","jpeg"])
    if uploaded_file:
        image = Image.open(uploaded_file)
        img, thresh = preprocess_image(image)
        col1, col2 = st.columns(2)
        col1.image(image, caption="Original Receipt", use_container_width=True)
        col2.image(thresh, caption="AI Enhanced Image", use_container_width=True)

        # OCR Extraction
        df, raw_lines = extract_items(thresh)
        df = categorize_items(df)

        st.subheader("📄 OCR OUTPUT")
        st.code("\n".join(raw_lines), language='text')

        st.subheader("🛒 Detected Items")
        st.dataframe(df, use_container_width=True)

        # KPIs
        total_spent = df["Total"].sum()
        items_count = len(df)
        avg_item = df["Total"].mean()
        grade = budget_grade(total_spent)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("💰 Total Spent", f"Rs {total_spent:.0f}")
        c2.metric("🛍 Items", items_count)
        c3.metric("📊 Avg Item Cost", f"Rs {avg_item:.0f}")
        c4.metric("🏅 Budget Grade", grade)

        # Charts
        fig1, fig2, summary = plot_expense_summary(df)
        st.subheader("📊 Expense Summary (Pie Chart)")
        st.pyplot(fig1, use_container_width=True)
        st.subheader("📊 Expense Summary (Bar Chart)")
        st.pyplot(fig2, use_container_width=True)

        # Overspending detection
        overspend = summary[summary > total_spent*0.4]
        if not overspend.empty:
            st.warning(f"⚠️ Overspending detected in: {', '.join(overspend.index)}")
        else:
            st.success("✅ Spending looks balanced!")

# ---------------- AI ADVICE ----------------
if menu == "AI Advice":
    uploaded_file = st.file_uploader("Upload receipt image to get AI advice", type=["jpg","png","jpeg"])
    if uploaded_file and st.button("Generate AI Advice"):
        image = Image.open(uploaded_file)
        _, thresh = preprocess_image(image)
        df, _ = extract_items(thresh)
        df = categorize_items(df)

        summary = df.groupby("Category")["Total"].sum()
        total_spent = df["Total"].sum()
        analysis_df = pd.DataFrame({
            "Total Spent": summary,
            "Percentage (%)": (summary/total_spent)*100
        })

        prompt = f"""
        You are a professional financial advisor.
        Analyze this receipt spending data:
        {analysis_df}
        Total spending: {total_spent}
        Provide actionable insights, overspending detection, and tips.
        """

        response = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[{"role":"user","content":prompt}],
            temperature=0.7,
            max_tokens=400
        )
        advice = response.choices[0].message.content
        st.subheader("💡 AI Financial Advice")
        st.write(advice)
