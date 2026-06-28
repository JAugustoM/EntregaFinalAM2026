import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import time
import plotly.graph_objects as plotly_go
import io
from datetime import datetime

# Importações do ReportLab para construir o PDF
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="RessonâncIA - Apoio ao Diagnóstico",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- ESTILIZAÇÃO CUSTOMIZADA (CSS) ---
st.markdown("""
    <style>
    .main-header { font-size: 2.5rem; font-family: 'serif'; color: #2C3333; margin-bottom: 0;}
    .sub-header { font-size: 1rem; color: #5c6262; margin-bottom: 2rem;}
    .disclaimer-box { background-color: #F8F5E9; border: 1px solid #D4C3A3; padding: 15px; border-radius: 8px; color: #5c6262; font-size: 0.9rem;}
    </style>
""", unsafe_allow_html=True)

# --- FUNÇÃO PARA GERAR O PDF ---
def create_pdf(predicted_class, confidence, info, inference_time):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, 
        pagesize=letter, 
        rightMargin=54, 
        leftMargin=54, 
        topMargin=54, 
        bottomMargin=54
    )
    story = []
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle', parent=styles['Heading1'], fontName='Helvetica-Bold',
        fontSize=24, textColor=colors.HexColor("#2C3333"), spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle', parent=styles['Normal'], fontName='Helvetica',
        fontSize=10, textColor=colors.HexColor("#5C6262"), spaceAfter=15
    )
    h2_style = ParagraphStyle(
        'SectionHeader', parent=styles['Heading2'], fontName='Helvetica-Bold',
        fontSize=13, textColor=colors.HexColor("#2C3333"), spaceBefore=14, spaceAfter=6
    )
    body_style = ParagraphStyle(
        'BodyTextCustom', parent=styles['Normal'], fontName='Helvetica',
        fontSize=10, leading=14, textColor=colors.HexColor("#333333"), spaceAfter=8
    )
    disclaimer_style = ParagraphStyle(
        'DisclaimerCustom', parent=styles['Normal'], fontName='Helvetica-Oblique',
        fontSize=8, leading=11, textColor=colors.HexColor("#7F8C8D"), spaceBefore=20
    )

    story.append(Paragraph("RessonâncIA 🧠", title_style))
    story.append(Paragraph(f"RELATÓRIO DE APOIO AO DIAGNÓSTICO · Emissão: {datetime.now().strftime('%d/%m/%Y %H:%M')} | CNN v1.0 - baseline", subtitle_style))
    
    line_table = Table([['']], colWidths=[504], rowHeights=[1])
    line_table.setStyle(TableStyle([('LINEABOVE', (0,0), (-1,-1), 1, colors.HexColor("#BDC3C7"))]))
    story.append(line_table)
    story.append(Spacer(1, 10))
    
    story.append(Paragraph("01. Resultado da Análise Automatizada", h2_style))
    res_text = f"<b>Classe Predita pelo Modelo:</b> {predicted_class}<br/>" \
               f"<b>Grau de Confiança:</b> {confidence:.1f}%<br/>" \
               f"<b>Tempo de Processamento (Inferência):</b> {inference_time:.0f} ms"
    story.append(Paragraph(res_text, body_style))
    
    story.append(Paragraph("02. Interpretação Assistida", h2_style))
    story.append(Paragraph(info['interpretacao'], body_style))
    
    story.append(Paragraph("03. Sobre o Achado", h2_style))
    story.append(Paragraph(info['sobre'], body_style))
    
    story.append(Paragraph("04. Características Clínicas Associadas", h2_style))
    data_carac = [
        [Paragraph("<b>Característica</b>", body_style), Paragraph("<b>Detalhe</b>", body_style)],
        [Paragraph("Origem", body_style), Paragraph(info['origem'], body_style)],
        [Paragraph("Comportamento", body_style), Paragraph(info['comportamento'], body_style)],
        [Paragraph("Sintoma Típico", body_style), Paragraph(info['sintoma'], body_style)],
        [Paragraph("Achados em MRI", body_style), Paragraph(info['mri'], body_style)],
        [Paragraph("Triagem Sugerida", body_style), Paragraph(f"<b>{info['triagem']}</b>", body_style)]
    ]
    t_carac = Table(data_carac, colWidths=[150, 354])
    t_carac.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor("#F2F4F4")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
    ]))
    story.append(t_carac)
    
    story.append(Paragraph("05. Desempenho Estatístico da Rede (Métricas de Validação)", h2_style))
    data_metrics = [
        [Paragraph("<b>Métrica</b>", body_style), Paragraph("<b>Performance de Teste para esta Classe</b>", body_style)],
        [Paragraph("Precisão (Precision)", body_style), Paragraph(info['precisao'], body_style)],
        [Paragraph("Revocação (Recall)", body_style), Paragraph(info['recall'], body_style)],
        [Paragraph("F1-Score", body_style), Paragraph(info['f1'], body_style)]
    ]
    t_metrics = Table(data_metrics, colWidths=[150, 354])
    t_metrics.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (1,0), colors.HexColor("#EAECEE")),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('BOTTOMPADDING', (0,0), (-1,-1), 5),
        ('TOPPADDING', (0,0), (-1,-1), 5),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor("#BDC3C7")),
    ]))
    story.append(t_metrics)
    
    disclaimer_text = "<b>Aviso de Isenção de Responsabilidade:</b> Este relatório técnico foi gerado por um sistema de " \
                      "inteligência artificial em caráter de protótipo acadêmico (Universidade de Brasília). O software serve " \
                      "exclusivamente como ferramenta acessória de triagem e suporte secundário à decisão médica. O resultado " \
                      "aqui expresso não constitui diagnóstico definitivo e deve ser validado, assinado e homologado obrigatoriamente " \
                      "por um radiologista ou médico especialista humanizado."
    story.append(Paragraph(disclaimer_text, disclaimer_style))
    
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

# --- CARREGAMENTO DO MODELO ---
@st.cache_resource
def load_classification_model():
    try:
        model = tf.keras.models.load_model('modelo_tumores_cerebrais.keras')
        return model
    except Exception as e:
        st.error(f"Erro ao carregar o modelo: {e}")
        return None

model = load_classification_model()

# Configuração estrita baseada na ordem do classification_report
CLASS_NAMES = ['Glioma', 'Meningioma', 'Sem tumor', 'Pituitário'] 
CLASS_COLORS = ['#C0392B', '#D4AC0D', '#2980B9', '#27AE60']

# --- BASE DE CONHECIMENTO CLÍNICO COM MÉTRICAS REAIS ---
clinical_info = {
    'Glioma': {
        'interpretacao': 'Lesão de contornos irregulares e sinal heterogêneo, com aparente infiltração do parênquima adjacente. Padrão sugestivo de glioma.',
        'sobre': 'O glioma surge nas células gliais — o tecido de suporte dos neurônios. É o tumor cerebral maligno mais comum. Cresce de forma infiltrativa.',
        'origem': 'Células gliais',
        'comportamento': 'Maligno, infiltrativo',
        'sintoma': 'Neurológico',
        'mri': 'Bordas irregulares',
        'triagem': 'Prioritário - Topo da fila',
        'f1': '74%', 'recall': '70%', 'precisao': '78%'
    },
    'Meningioma': {
        'interpretacao': 'Lesão extra-axial, bem delimitada, com base dural. Padrão sugestivo de meningioma.',
        'sobre': 'O meningioma é um tumor que se desenvolve nas meninges (membranas que envolvem o cérebro e a medula espinhal). Geralmente benigno e de crescimento lento.',
        'origem': 'Meninges (Células aracnoides)',
        'comportamento': 'Geralmente benigno',
        'sintoma': 'Cefaleia, compressão focal',
        'mri': 'Bem circunscrito, cauda dural',
        'triagem': 'Eletivo - Avaliação ambulatorial',
        'f1': '72%', 'recall': '69%', 'precisao': '76%'
    },
    'Sem tumor': {
        'interpretacao': 'Parênquima encefálico sem evidências de lesões expansivas ou alterações de sinal significativas. Sistema ventricular e espaços liquóricos preservados.',
        'sobre': 'Exame dentro dos limites da normalidade para a idade do paciente. Nenhuma anomalia morfológica detectada na análise atual.',
        'origem': 'N/A',
        'comportamento': 'Normal',
        'sintoma': 'N/A',
        'mri': 'Aspecto anatômico preservado',
        'triagem': 'Rotina',
        'f1': '87%', 'recall': '98%', 'precisao': '78%'
    },
    'Pituitário': {
        'interpretacao': 'Massa na região selar, com possível compressão do quiasma óptico. Padrão sugestivo de adenoma pituitário.',
        'sobre': 'Tumor que se desenvolve na glândula pituitária (hipófise). Pode ser funcionante (produz hormônios) ou não funcionante.',
        'origem': 'Glândula Pituitária',
        'comportamento': 'Benigno',
        'sintoma': 'Alteração visual/hormonal',
        'mri': 'Massa selar',
        'triagem': 'Urgência relativa',
        'f1': '90%', 'recall': '87%', 'precisao': '94%'
    }
}

# --- CABEÇALHO DA INTERFACE ---
st.markdown("<h1 class='main-header'>RessonâncIA ⚕️</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>APOIO AO DIAGNÓSTICO · MRI | <i>CNN v1.0 - baseline</i> · 🟢 Modelo ativo</p>", unsafe_allow_html=True)

st.markdown("""
<div class='disclaimer-box'>
    ⚠️ <strong>Ferramenta de apoio à decisão.</strong> O RessonâncIA não substitui a avaliação de um radiologista; 
    toda predição deve ser confirmada por profissional habilitado. Protótipo acadêmico – Grupo 1, Universidade de Brasília.
</div>
<br>
""", unsafe_allow_html=True)

# --- LAYOUT DE COLUNAS ---
col1, col2, col3 = st.columns([1.2, 1.3, 1.3], gap="large")

uploaded_file = st.sidebar.file_uploader("Carregar ressonância (.jpg, .png)", type=["jpg", "png", "jpeg"])

# Variáveis globais de controle para a montagem do PDF no rodapé
predicted_class = None
confidence = 0.0
info = None
inference_time = 0.0

with col1:
    st.subheader("01. Exame de entrada")
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, width='stretch', caption="Imagem carregada")
        if st.button("Novo exame", width='stretch'):
            st.session_state.clear()
            st.rerun()
    else:
        st.info("👆 Carregue uma imagem no menu lateral para iniciar a análise.")
        st.markdown("<div style='height: 300px; border: 2px dashed #ccc; border-radius: 10px; display: flex; align-items: center; justify-content: center; color: #aaa;'>Aguardando exame...</div>", unsafe_allow_html=True)

with col2:
    st.subheader("02. Predição do modelo")
    if uploaded_file is not None and model is not None:
        img_resized = image.resize((224, 224))
        img_array = tf.keras.utils.img_to_array(img_resized)
        img_array = np.expand_dims(img_array, axis=0)
        
        start_time = time.time()
        predictions = model.predict(img_array)
        end_time = time.time()
        inference_time = (end_time - start_time) * 1000
        
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_NAMES[predicted_class_idx]
        confidence = np.max(predictions[0]) * 100
        
        st.success(f"**Classe Predita:**\n### {predicted_class} ({confidence:.1f}%)")
        
        fig = plotly_go.Figure(data=[plotly_go.Pie(
            labels=CLASS_NAMES, 
            values=predictions[0] * 100,
            hole=.6,
            marker_colors=CLASS_COLORS,
            textinfo='none'
        )])
        fig.update_layout(
            margin=dict(t=0, b=0, l=0, r=0), height=200, showlegend=True,
            legend=dict(orientation="v", yanchor="middle", y=0.5, xanchor="left", x=1)
        )
        fig.add_annotation(dict(x=0.23, y=0.5, text=f"<b>{confidence:.0f}%</b><br>PREDITA", showarrow=False, font=dict(size=14)))
        
        st.markdown("**Distribuição de Probabilidades**")
        st.plotly_chart(fig, width='stretch', config={'displayModeBar': False})
        
        c1, c2 = st.columns(2)
        c1.metric("Inferência", f"{inference_time:.0f} ms")
        c2.metric("Resolução", "224 x 224")
    else:
        st.markdown("<br><br><br><br><div style='text-align: center; color: #aaa;'>🔍<br>Aguardando análise de um exame</div>", unsafe_allow_html=True)

with col3:
    st.subheader("03. Apoio clínico")
    if uploaded_file is not None and model is not None:
        info = clinical_info[predicted_class]
        
        st.markdown("##### INTERPRETAÇÃO ASSISTIDA")
        st.write(info['interpretacao'])
        
        st.markdown("---")
        st.markdown("##### SOBRE O ACHADO")
        st.write(info['sobre'])
        
        st.markdown(f"""
        | Característica | Detalhe |
        | :--- | :--- |
        | **Origem** | {info['origem']} |
        | **Comportamento** | {info['comportamento']} |
        | **Sintoma Típico** | {info['sintoma']} |
        | **No MRI** | {info['mri']} |
        """)
        
        st.markdown("---")
        st.markdown("##### TRIAGEM SUGERIDA")
        if "Prioritário" in info['triagem']:
            st.error(info['triagem'])
        elif "Eletivo" in info['triagem'] or "Rotina" in info['triagem']:
            st.success(info['triagem'])
        else:
            st.warning(info['triagem'])
            
        st.markdown("---")
        st.markdown("##### DESEMPENHO NA CLASSE")
        c1, c2, c3 = st.columns(3)
        c1.metric("F1-Score", info['f1'])
        c2.metric("Recall", info['recall'])
        c3.metric("Precisão", info['precisao'])
    else:
         st.write("Selecione e analise um exame para ver a leitura assistida, a explicação do achado e a triagem sugerida.")

# --- FOOTER COM GERADOR DE PDF REAL ---
if uploaded_file is not None and predicted_class is not None:
    st.markdown("---")
    f_col1, f_col2 = st.columns([4, 1])
    f_col1.markdown(f"**Predição:** <span style='color: #C0392B;'>{predicted_class}</span> - {confidence:.1f}% de confiança - *aguardando validação do radiologista*", unsafe_allow_html=True)
    
    pdf_bytes = create_pdf(predicted_class, confidence, info, inference_time)
    
    f_col2.download_button(
        label="📄 Gerar relatório",
        data=pdf_bytes,
        file_name=f"relatorio_ressonancia_{predicted_class.lower().replace(' ', '_')}.pdf",
        mime="application/pdf",
        width='stretch'
    )
