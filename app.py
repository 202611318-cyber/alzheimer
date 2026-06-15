import streamlit as st
import pandas as pd
import joblib
import random

# -----------------------------
# 페이지 설정
# -----------------------------
st.set_page_config(
    page_title="NeuroCare AI - Alzheimer Risk",
    page_icon="🏥",
    layout="wide"
)

# -----------------------------
# 힐링 메시지
# -----------------------------
messages = [
"결과는 예측일 뿐입니다. 오늘 당신이 나누는 따뜻한 대화가 뇌를 더 건강하게 만듭니다.",
"기억의 속도는 저마다 다릅니다. 지금 이 순간을 소중히 채워나가는 것이 중요합니다.",
"어떤 결과든 당신의 가치는 변하지 않습니다. 당신의 곁에는 늘 함께하는 이들이 있습니다.",
"뇌 건강은 오늘부터 시작됩니다. 규칙적인 운동과 건강한 식단으로 내일을 준비하세요.",
"오늘 알게 된 정보는 두려움이 아닌, 더 건강한 삶을 향한 소중한 나침반입니다.",
"기억을 지키는 가장 좋은 방법은 지속적인 관심입니다. 매일 조금씩 뇌를 깨워주세요.",
"마음의 안정과 충분한 수면은 기억력을 지키는 가장 강력한 방패입니다.",
"마주하는 용기가 기억을 지킵니다. 조금이라도 염려된다면 전문가와 편안하게 상담해 보세요.",
"빠른 확인은 가장 현명한 예방법입니다. 정기적인 체크로 소중한 추억을 오래도록 지키세요.",
"혼자 고민하지 마세요. 기술의 발전과 의료진의 도움으로 우리는 더 나은 내일을 만들 수 있습니다."
]

# -----------------------------
# 모델 로드
# -----------------------------
log_reg = joblib.load("alzheimer_model.pkl")
X_train_columns = joblib.load("X_train_columns.pkl")

# -----------------------------
# CSS (병원 느낌 디자인)
# -----------------------------
st.markdown("""
<style>

/* 전체 배경 */
.main {
    background-color: #f4f7fb;
}

/* 헤더 */
h1 {
    color: #0f172a;
    font-weight: 800;
}

/* 카드 */
.card {
    background: white;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0px 6px 20px rgba(0,0,0,0.08);
    margin-bottom: 20px;
}

/* 버튼 (병원 스타일 파란색) */
.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #2563eb, #1e40af);
    color: white;
    font-size: 18px;
    padding: 14px;
    border-radius: 12px;
    border: none;
}

.stButton > button:hover {
    transform: scale(1.01);
    background: linear-gradient(90deg, #1d4ed8, #1e3a8a);
}

/* 입력 강조 (초록 포커스) */
input:focus {
    border: 2px solid #22c55e !important;
    box-shadow: 0 0 0 2px rgba(34,197,94,0.2) !important;
}

/* 사이드 글 */
.small {
    color: #64748b;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# 타이틀
# -----------------------------
st.title("🏥 NeuroCare AI - Alzheimer Risk Prediction")
st.caption("AI 기반 인지 기능 저하 위험 분석 시스템")

# -----------------------------
# 입력 영역
# -----------------------------
with st.container():
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("📋 환자 정보 입력")

    col1, col2 = st.columns(2)

    with col1:
        나이 = st.number_input("나이", 40, 100, 65)

        성별 = st.selectbox("성별", [0, 1],
            format_func=lambda x: "남성" if x == 0 else "여성")

        민족 = st.selectbox("민족", [0, 1, 2, 3],
            format_func=lambda x: ["백인", "아프리카계", "아시아", "기타"][x])

        교육수준 = st.selectbox("교육 수준", [0, 1, 2, 3],
            format_func=lambda x: ["없음", "고등학교", "학사", "대학원+" ][x])

        BMI = st.number_input("BMI", 10.0, 50.0, 25.0)

    with col2:
        흡연 = st.selectbox("흡연", [0, 1],
            format_func=lambda x: "비흡연" if x == 0 else "흡연")

        알코올소비 = st.slider("알코올 소비", 0.0, 20.0, 5.0)

        신체활동 = st.slider("신체활동", 0.0, 10.0, 3.0)

        식단의질 = st.slider("식단의 질", 0.0, 10.0, 5.0)

        수면의질 = st.slider("수면의 질", 4.0, 10.0, 7.0)

        가족력 = st.selectbox("가족력", [0, 1],
            format_func=lambda x: "없음" if x == 0 else "있음")

    st.markdown('</div>', unsafe_allow_html=True)

# -----------------------------
# 예측 버튼
# -----------------------------
predict_btn = st.button("🔍 AI 진단 시작")

# -----------------------------
# 예측 실행
# -----------------------------
if predict_btn:

    user_input_df = pd.DataFrame({
        '나이': [나이],
        '성별': [성별],
        '민족': [민족],
        '교육 수준': [교육수준],
        'BMI': [BMI],
        '흡연': [흡연],
        '알코올 소비': [알코올소비],
        '신체활동': [신체활동],
        '식단의 질': [식단의질],
        '수면의 질': [수면의질],
        '가족력': [가족력]
    })

    categorical_cols = ['성별','민족','교육 수준','흡연','가족력']

    user_processed_data = user_input_df.copy()

    for col in categorical_cols:
        user_processed_data[col] = user_processed_data[col].astype('category')

    user_processed_data = pd.get_dummies(
        user_processed_data,
        columns=categorical_cols,
        drop_first=True
    )

    user_processed_data = user_processed_data.reindex(
        columns=X_train_columns,
        fill_value=0
    )

    predicted_class = log_reg.predict(user_processed_data)[0]
    prob = log_reg.predict_proba(user_processed_data)[0]

    risk = prob[1] * 100

    # -----------------------------
    # 결과 출력
    # -----------------------------
    st.markdown("---")
    st.subheader("📊 진단 결과")

    # 위험도 메시지
    if risk >= 80:
        msg = "🚨 매우 높은 위험"
        color = "#dc2626"

    elif risk >= 60:
        msg = "⚠️ 높은 위험"
        color = "#f97316"

    elif risk >= 40:
        msg = "🟡 주의 필요"
        color = "#eab308"

    else:
        msg = "🟢 정상 범위"
        color = "#16a34a"

    # 큰 결과 카드
    st.markdown(f"""
    <div style="
        padding: 35px;
        border-radius: 20px;
        background-color: {color};
        color: white;
        font-size: 30px;
        font-weight: bold;
        text-align: center;
        box-shadow: 0px 8px 25px rgba(0,0,0,0.2);
        white-space: pre-line;
    ">
    {msg}

    알츠하이머 확률: {risk:.2f}%
    </div>
    """, unsafe_allow_html=True)

    # 확률
    col1, col2 = st.columns(2)

    with col1:
        st.metric("정상 확률", f"{prob[0]*100:.1f}%")

    with col2:
        st.metric("알츠하이머 확률", f"{prob[1]*100:.1f}%")

    st.progress(float(prob[1]))

    # -----------------------------
    # 랜덤 힐링 메시지
    # -----------------------------
    st.markdown("---")

    st.markdown(f"""
    <div style="
        padding: 20px;
        border-radius: 15px;
        background-color: #e0f2fe;
        color: #0f172a;
        font-size: 18px;
        text-align: center;
        font-weight: 500;
    ">
    💙 {random.choice(messages)}
    </div>
    """, unsafe_allow_html=True)