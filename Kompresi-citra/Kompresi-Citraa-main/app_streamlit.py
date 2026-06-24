import streamlit as st
import os
import time
import tempfile
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import io
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64
from datetime import datetime
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import euclidean
import cv2

# Import compression/decompression functions
from algorithms.rle import compress_file as rle_compress
from algorithms.rle import decompress_file as rle_decompress
from algorithms.lzw import compress_file as lzw_compress
from algorithms.lzw import decompress_file as lzw_decompress
from algorithms.huffman import compress_file as huffman_compress
from algorithms.huffman import decompress_file as huffman_decompress

# Page configurations
st.set_page_config(
    page_title="Kompresi Image | Analisis Kompresi Citra",
    page_icon="🗜️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600&display=swap');
    @import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css');
    
    * { font-family: 'Inter', sans-serif; }
    
    .stApp {
        background: linear-gradient(135deg, #0a0a1a 0%, #0f0f2e 50%, #0a0a1a 100%);
    }
    
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f2e 0%, #0a0a1a 100%);
        border-right: 1px solid rgba(59, 130, 246, 0.1);
        box-shadow: 4px 0 20px rgba(0, 0, 0, 0.3);
    }
    
    div[data-testid="stSidebar"] .stButton > button {
        background: transparent !important;
        border: 1px solid transparent !important;
        color: #94a3b8 !important;
        text-align: left !important;
        padding: 12px 16px !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        border-radius: 12px !important;
        transition: all 0.3s ease !important;
        margin: 2px 0 !important;
        width: 100% !important;
        box-shadow: none !important;
        display: flex !important;
        align-items: center !important;
        gap: 8px !important;
        justify-content: flex-start !important;
        height: auto !important;
        line-height: 1.5 !important;
    }
    
    div[data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(59, 130, 246, 0.1) !important;
        color: #f8fafc !important;
        border-color: rgba(59, 130, 246, 0.2) !important;
        transform: translateX(4px) !important;
    }
    
    @keyframes gradient-shift {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    
    @keyframes float {
        0% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
        100% { transform: translateY(0px); }
    }
    
    @keyframes icon-float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-8px); }
    }
    
    .float-animation { animation: float 3s ease-in-out infinite; }
    
    .page-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60a5fa, #a78bfa, #34d399);
        background-size: 200% 200%;
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: gradient-shift 3s ease infinite;
        margin-bottom: 0.5rem;
    }
    
    .page-subtitle {
        color: #64748b;
        font-size: 1rem;
        font-weight: 400;
        margin-bottom: 2rem;
    }
    
    .glass-card {
        background: linear-gradient(135deg, rgba(30, 30, 50, 0.6) 0%, rgba(20, 20, 40, 0.8) 100%);
        backdrop-filter: blur(20px);
        border-radius: 20px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
        margin-bottom: 16px;
    }
    
    .glass-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, rgba(59, 130, 246, 0.5), transparent);
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .glass-card:hover {
        transform: translateY(-2px);
        border: 1px solid rgba(59, 130, 246, 0.2);
    }
    
    .glass-card:hover::before { opacity: 1; }
    
    .winner-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(20, 20, 40, 0.8) 100%);
        border: 2px solid rgba(16, 185, 129, 0.3);
        box-shadow: 0 20px 40px rgba(16, 185, 129, 0.15);
    }
    
    .stats-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(100px, 1fr));
        gap: 10px;
        margin: 12px 0;
    }
    
    .stat-box {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        padding: 12px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.05);
        transition: all 0.3s ease;
    }
    
    .stat-box:hover {
        background: rgba(255, 255, 255, 0.06);
        transform: scale(1.05);
    }
    
    .stat-value {
        font-size: 1.4rem;
        font-weight: 700;
        background: linear-gradient(135deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .stat-label {
        color: #64748b;
        font-size: 0.7rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 4px;
    }
    
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 4px;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    
    .badge-primary {
        background: rgba(59, 130, 246, 0.2);
        color: #60a5fa;
        border: 1px solid rgba(59, 130, 246, 0.3);
    }
    
    .badge-success {
        background: rgba(16, 185, 129, 0.2);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.3);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 12px 24px;
        border-radius: 12px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.3);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(139, 92, 246, 0.5);
    }
    
    .matrix-container {
        background: rgba(0, 0, 0, 0.3);
        border-radius: 16px;
        padding: 20px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .quality-meter {
        width: 100%;
        height: 8px;
        background: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        overflow: hidden;
        margin: 10px 0;
    }
    
    .quality-fill {
        height: 100%;
        border-radius: 10px;
        transition: width 1s ease;
    }
    
    .stRadio [role="radiogroup"] {
        display: flex;
        gap: 10px;
        background: rgba(255, 255, 255, 0.03);
        padding: 8px;
        border-radius: 16px;
    }
    
    .stRadio label {
        padding: 8px 16px !important;
        border-radius: 12px !important;
        transition: all 0.3s ease !important;
        font-weight: 500 !important;
    }
    
    .sidebar-section {
        color: #64748b;
        font-size: 0.7rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        padding: 8px 12px;
        margin-top: 16px;
        margin-bottom: 4px;
        font-weight: 600;
    }
    
    .algo-logo-container {
        display: flex;
        justify-content: center;
        gap: 8px;
        margin: 10px 0;
    }
    
    .algo-logo {
        width: 40px;
        height: 40px;
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.2rem;
        animation: icon-float 2s ease-in-out infinite;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
    }
    
    .algo-logo:nth-child(1) { animation-delay: 0s; }
    .algo-logo:nth-child(2) { animation-delay: 0.3s; }
    .algo-logo:nth-child(3) { animation-delay: 0.6s; }
    
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: rgba(255, 255, 255, 0.02); }
    ::-webkit-scrollbar-thumb { background: rgba(59, 130, 246, 0.3); border-radius: 10px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(59, 130, 246, 0.5); }
    ::selection { background: rgba(59, 130, 246, 0.3); color: white; }
    
    .stDataFrame {
        border-radius: 12px !important;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }
    </style>
""", unsafe_allow_html=True)


# ================= HELPER FUNCTIONS =================

def get_hex_dump(file_bytes, max_bytes=48):
    """Enhanced hex dump with line numbers."""
    if not file_bytes:
        return "No data"
    try:
        data = file_bytes[:max_bytes]
        hex_dump = []
        for i in range(0, len(data), 8):
            chunk = data[i:i+8]
            hex_str = " ".join(f"{b:02X}" for b in chunk)
            if len(chunk) < 8:
                hex_str = hex_str.ljust(23)
            ascii_str = "".join(chr(b) if 32 <= b <= 126 else "·" for b in chunk)
            hex_dump.append(f"  {i:04X} │ {hex_str} │ {ascii_str}")
        return "\n".join(hex_dump)
    except Exception as e:
        return f"Error: {str(e)}"


def calculate_metrics(arr1, arr2):
    """Calculate basic MSE and PSNR."""
    try:
        if arr1.shape != arr2.shape:
            return {"mse": None, "psnr": None}
        mse = np.mean((arr1.astype(float) - arr2.astype(float)) ** 2)
        if mse == 0:
            psnr = float('inf')
        else:
            psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        return {"mse": float(mse), "psnr": float(psnr) if psnr != float('inf') else psnr}
    except:
        return {"mse": None, "psnr": None}


def calculate_advanced_metrics(arr_orig, arr_dec):
    """Calculate comprehensive quality metrics including confusion matrix."""
    try:
        if arr_orig.shape != arr_dec.shape:
            return None
            
        # Convert to grayscale if needed
        if len(arr_orig.shape) == 3:
            orig_gray = np.mean(arr_orig, axis=2).astype(np.uint8)
            dec_gray = np.mean(arr_dec, axis=2).astype(np.uint8)
        else:
            orig_gray = arr_orig.astype(np.uint8)
            dec_gray = arr_dec.astype(np.uint8)
        
        # Flatten arrays
        flat_orig = orig_gray.flatten().astype(np.int32)
        flat_dec = dec_gray.flatten().astype(np.int32)
        
        # Basic metrics
        mse = float(np.mean((flat_orig.astype(float) - flat_dec.astype(float)) ** 2))
        psnr = float(20 * np.log10(255.0 / np.sqrt(mse))) if mse > 0 else float('inf')
        
        # Correlation
        if len(flat_orig) > 1 and np.std(flat_orig) > 0 and np.std(flat_dec) > 0:
            correlation = float(np.corrcoef(flat_orig, flat_dec)[0, 1])
        else:
            correlation = 1.0
        
        # SSIM (simplified)
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        mu1, mu2 = float(np.mean(flat_orig)), float(np.mean(flat_dec))
        sigma1_sq = float(np.var(flat_orig))
        sigma2_sq = float(np.var(flat_dec))
        if len(flat_orig) > 1:
            sigma12 = float(np.cov(flat_orig, flat_dec)[0, 1])
        else:
            sigma12 = 0.0
        
        if (mu1**2 + mu2**2 + c1) * (sigma1_sq + sigma2_sq + c2) > 0:
            ssim = float(((2 * mu1 * mu2 + c1) * (2 * sigma12 + c2)) / 
                        ((mu1**2 + mu2**2 + c1) * (sigma1_sq + sigma2_sq + c2)))
        else:
            ssim = 1.0
        
        # Pixel difference statistics
        diff = flat_orig - flat_dec
        abs_diff = np.abs(diff)
        
        max_diff = int(np.max(abs_diff))
        mean_diff = float(np.mean(abs_diff))
        std_diff = float(np.std(abs_diff))
        
        # Create confusion matrix based on pixel intensity categories
        bins = [0, 51, 102, 153, 204, 256]
        labels = ['Sgt Gelap', 'Gelap', 'Sedang', 'Terang', 'Sgt Terang']
        
        orig_binned = np.digitize(flat_orig, bins) - 1
        dec_binned = np.digitize(flat_dec, bins) - 1
        orig_binned = np.clip(orig_binned, 0, len(labels)-1)
        dec_binned = np.clip(dec_binned, 0, len(labels)-1)
        
        cm = confusion_matrix(orig_binned, dec_binned, labels=range(len(labels)))
        
        # Per-class metrics
        n_classes = len(labels)
        precision = np.zeros(n_classes)
        recall = np.zeros(n_classes)
        f1_score = np.zeros(n_classes)
        
        for i in range(n_classes):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            
            precision[i] = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            recall[i] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            f1_score[i] = float(2 * (precision[i] * recall[i]) / (precision[i] + recall[i])) if (precision[i] + recall[i]) > 0 else 0.0
        
        # Overall accuracy
        accuracy = float(np.trace(cm) / np.sum(cm)) if np.sum(cm) > 0 else 1.0
        
        # Pixel match percentage
        pixel_match = float(np.sum(diff == 0) / len(diff) * 100)
        
        # Create difference map for visualization
        diff_map = np.abs(orig_gray.astype(np.int32) - dec_gray.astype(np.int32))
        diff_map = np.clip(diff_map, 0, 255).astype(np.uint8)
        
        # Ensure diff_map is 2D
        if len(diff_map.shape) > 2:
            diff_map = diff_map[:, :, 0] if diff_map.shape[2] >= 1 else diff_map.squeeze()
        
        return {
            "mse": mse,
            "psnr": psnr,
            "correlation": correlation,
            "ssim": ssim,
            "max_diff": max_diff,
            "mean_diff": mean_diff,
            "std_diff": std_diff,
            "pixel_match": pixel_match,
            "confusion_matrix": cm,
            "labels": labels,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "accuracy": accuracy,
            "diff_histogram": abs_diff,
            "diff_map": diff_map,
            "orig_gray": orig_gray,
            "dec_gray": dec_gray
        }
    except Exception as e:
        st.error(f"Error calculating advanced metrics: {str(e)}")
        import traceback
        st.code(traceback.format_exc())
        return None


def create_confusion_matrix_heatmap(cm, labels, algo_name, algo_color):
    """Create interactive confusion matrix visualization."""
    row_sums = cm.sum(axis=1).astype(float)
    row_sums[row_sums == 0] = 1.0
    cm_norm = cm.astype('float') / row_sums[:, np.newaxis] * 100
    
    fig = go.Figure(data=go.Heatmap(
        z=cm,
        x=labels,
        y=labels,
        colorscale=[
            [0, '#1a1a3e'],
            [0.3, '#16215e'],
            [0.6, '#3d2b7e'],
            [0.8, '#7b3fa3'],
            [1, algo_color]
        ],
        text=[[f"<b>{cm[i,j]}</b><br>({cm_norm[i,j]:.1f}%)" for j in range(len(labels))] for i in range(len(labels))],
        texttemplate="%{text}",
        textfont={"size": 11, "color": "white", "family": "Inter"},
        hoverongaps=False,
        hovertemplate='<b>Actual: %{y}</b><br><b>Predicted: %{x}</b><br>Pixels: %{z}<extra></extra>'
    ))
    
    fig.update_layout(
        title=dict(
            text=f'<b>Confusion Matrix - {algo_name}</b><br><sub>Klasifikasi Intensitas Piksel</sub>',
            font=dict(size=16, family='Inter', color='#f8fafc'),
            x=0.5
        ),
        xaxis=dict(title='Hasil Dekompresi', tickfont=dict(size=11)),
        yaxis=dict(title='Gambar Asli', tickfont=dict(size=11)),
        template='plotly_dark',
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='Inter', color='#f8fafc'),
        height=450,
        margin=dict(t=80, b=60, l=80, r=40)
    )
    
    return fig


def create_pixel_diff_heatmap(diff_map, algo_name, algo_color):
    """Create heatmap of pixel differences - SAFE VERSION."""
    try:
        # Validate input
        if diff_map is None:
            return go.Figure()
        
        if not isinstance(diff_map, np.ndarray):
            return go.Figure()
        
        if diff_map.size == 0:
            return go.Figure()
        
        # Ensure 2D array
        if len(diff_map.shape) > 2:
            diff_map = diff_map.squeeze()
            if len(diff_map.shape) > 2:
                diff_map = diff_map[:, :, 0]
        
        # Ensure proper type
        diff_map = diff_map.astype(np.uint8)
        
        # Downsample if too large for display
        max_display_size = 200
        h, w = diff_map.shape[:2]
        
        if h > max_display_size or w > max_display_size:
            scale = min(max_display_size / h, max_display_size / w)
            new_h, new_w = int(h * scale), int(w * scale)
            if new_h > 0 and new_w > 0:
                diff_map_display = cv2.resize(diff_map, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                diff_map_display = diff_map
        else:
            diff_map_display = diff_map
        
        # Create heatmap
        fig = go.Figure(data=go.Heatmap(
            z=diff_map_display.tolist() if hasattr(diff_map_display, 'tolist') else diff_map_display,
            colorscale=[
                [0.0, '#000000'],
                [0.25, '#1a1a3e'],
                [0.5, '#3d2b7e'],
                [0.75, algo_color],
                [1.0, '#ffffff']
            ],
            showscale=True,
            colorbar=dict(
                title=dict(text='Perbedaan<br>Intensitas', font=dict(color='#f8fafc')),
                tickfont=dict(color='#f8fafc')
            ),
            zmin=0,
            zmax=255
        ))
        
        fig.update_layout(
            title=dict(
                text=f'<b>Pixel Difference Map - {algo_name}</b><br><sub>Area terang menunjukkan perbedaan piksel</sub>',
                font=dict(size=14, family='Inter', color='#f8fafc')
            ),
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=400,
            xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
            yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1),
            margin=dict(t=60, b=30, l=30, r=30)
        )
        
        return fig
    except Exception as e:
        # Return empty figure on error
        st.warning(f"Tidak dapat membuat difference map: {str(e)}")
        return go.Figure()


def create_metrics_gauge(value, title, max_val=100, color="#60a5fa"):
    """Create gauge chart for metrics."""
    try:
        # Ensure value is valid
        if value is None or (isinstance(value, float) and np.isnan(value)):
            value = 0.0
        value = float(value)
        
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=value,
            title={'text': title, 'font': {'size': 13, 'color': '#f8fafc'}},
            delta={'reference': max_val, 'decreasing': {'color': '#ef4444'}, 'increasing': {'color': '#34d399'}},
            gauge={
                'axis': {'range': [None, max_val], 'tickcolor': '#94a3b8', 'tickfont': {'size': 10}},
                'bar': {'color': color, 'thickness': 0.2},
                'bgcolor': 'rgba(255,255,255,0.05)',
                'borderwidth': 1,
                'bordercolor': 'rgba(255,255,255,0.1)',
                'steps': [
                    {'range': [0, max_val*0.5], 'color': 'rgba(255,255,255,0.02)'},
                    {'range': [max_val*0.5, max_val*0.8], 'color': 'rgba(255,255,255,0.04)'},
                    {'range': [max_val*0.8, max_val], 'color': 'rgba(255,255,255,0.06)'}
                ],
                'threshold': {
                    'line': {'color': 'white', 'width': 2},
                    'thickness': 0.8,
                    'value': max_val * 0.99
                }
            },
            number={'font': {'size': 20, 'color': '#f8fafc'}, 'suffix': '%' if max_val == 100 else ''}
        ))
        
        fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=220,
            margin=dict(t=50, b=10, l=30, r=30)
        )
        
        return fig
    except Exception as e:
        return go.Figure()


def create_diff_histogram(diff_data, algo_name, algo_color):
    """Create histogram of pixel differences - SAFE VERSION."""
    try:
        if diff_data is None or len(diff_data) == 0:
            return go.Figure()
        
        # Ensure data is 1D
        diff_data = np.array(diff_data).flatten()
        
        # Filter extreme values for better display
        diff_data = diff_data[np.abs(diff_data) <= 255]
        
        if len(diff_data) == 0:
            return go.Figure()
        
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=diff_data,
            nbinsx=50,
            marker=dict(
                color=algo_color,
                opacity=0.8,
                line=dict(color='rgba(255,255,255,0.2)', width=1)
            ),
            hovertemplate='Diff: %{x}<br>Count: %{y}<extra></extra>',
            name='Perbedaan'
        ))
        
        # Add vertical line at 0
        fig.add_vline(x=0, line_dash="dash", line_color="white", opacity=0.5, 
                     annotation_text="No Difference", annotation_position="top right")
        
        fig.update_layout(
            title=dict(
                text=f'<b>Distribusi Perbedaan Piksel - {algo_name}</b>',
                font=dict(size=14, color='#f8fafc')
            ),
            xaxis_title='Perbedaan Nilai Intensitas',
            yaxis_title='Frekuensi',
            template='plotly_dark',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            font=dict(family='Inter', color='#f8fafc'),
            height=400,
            showlegend=False,
            bargap=0.05
        )
        
        return fig
    except Exception as e:
        st.warning(f"Tidak dapat membuat histogram: {str(e)}")
        return go.Figure()


# ================= SESSION STATE =================
if 'comp_results' not in st.session_state:
    st.session_state.comp_results = None
if 'uploaded_filename' not in st.session_state:
    st.session_state.uploaded_filename = ""
if 'orig_size_bytes' not in st.session_state:
    st.session_state.orig_size_bytes = 0
if 'advanced_metrics' not in st.session_state:
    st.session_state.advanced_metrics = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Dashboard"
if 'selected_algo_matrix' not in st.session_state:
    st.session_state.selected_algo_matrix = "Huffman"


# ================= SIDEBAR =================
with st.sidebar:
    # Logo dengan ikon algoritma
    st.markdown("""
        <div style="text-align: center; padding: 20px 0; border-bottom: 1px solid rgba(255, 255, 255, 0.05); margin-bottom: 20px;">
            <div class="algo-logo-container">
                <div class="algo-logo" style="background: linear-gradient(135deg, #3b82f6, #2563eb);">
                    <span>🌳</span>
                </div>
                <div class="algo-logo" style="background: linear-gradient(135deg, #8b5cf6, #7c3aed);">
                    <span>📚</span>
                </div>
                <div class="algo-logo" style="background: linear-gradient(135deg, #10b981, #059669);">
                    <span>🔄</span>
                </div>
            </div>
            <h2 style="font-size: 1.4rem; font-weight: 800; background: linear-gradient(135deg, #60a5fa, #a78bfa, #34d399); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin: 12px 0 0 0;">
                Kompresi Image
            </h2>
            <p style="color: #64748b; font-size: 0.75rem; margin: 4px 0 0 0;">Analisis Kompresi Citra</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Navigation Section
    st.markdown('<p class="sidebar-section">📋 NAVIGASI UTAMA</p>', unsafe_allow_html=True)
    
    menu_items = [
        {"id": "Dashboard", "icon": "📊", "label": "Dashboard"},
        {"id": "Kompresi", "icon": "🗜️", "label": "Kompresi Gambar"},
        {"id": "Matrix", "icon": "🔢", "label": "Matrix & Metrik"},
        {"id": "Dataset", "icon": "💾", "label": "Analisis Dataset"},
        {"id": "Grafik", "icon": "📈", "label": "Visualisasi"}
    ]
    
    for item in menu_items:
        is_active = st.session_state.current_page == item["id"]
        
        if is_active:
            st.markdown(f"""
                <div style="
                    background: linear-gradient(135deg, rgba(59, 130, 246, 0.2), rgba(139, 92, 246, 0.2));
                    border: 1px solid rgba(59, 130, 246, 0.3);
                    border-radius: 12px;
                    padding: 12px 16px;
                    margin: 4px 0;
                    color: #f8fafc;
                    font-weight: 600;
                    font-size: 0.9rem;
                    display: flex;
                    align-items: center;
                    gap: 8px;
                    box-shadow: 0 4px 15px rgba(59, 130, 246, 0.1);
                    cursor: default;
                ">
                    {item['icon']} {item['label']}
                    <span style="margin-left: auto; color: #60a5fa; font-size: 0.6rem;">●</span>
                </div>
            """, unsafe_allow_html=True)
        else:
            if st.button(f"{item['icon']}  {item['label']}", key=f"nav_{item['id']}", use_container_width=True):
                st.session_state.current_page = item["id"]
                st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div style="height: 1px; background: rgba(255,255,255,0.05); margin: 16px 0;"></div>', unsafe_allow_html=True)
    
    # Quick status
    if st.session_state.comp_results is not None:
        st.markdown("""
            <div style="padding: 12px; background: rgba(16, 185, 129, 0.1); border-radius: 12px; border: 1px solid rgba(16, 185, 129, 0.2);">
                <p style="color: #34d399; font-size: 0.8rem; margin: 0; text-align: center;">✅ Data Kompresi Tersedia</p>
            </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
            <div style="padding: 12px; background: rgba(251, 191, 36, 0.1); border-radius: 12px; border: 1px solid rgba(251, 191, 36, 0.2);">
                <p style="color: #fbbf24; font-size: 0.8rem; margin: 0; text-align: center;">⚠️ Upload gambar terlebih dahulu</p>
            </div>
        """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("""
        <div style="margin-top: 20px; padding-top: 16px; border-top: 1px solid rgba(255,255,255,0.05);">
            <p style="color: #64748b; font-size: 0.7rem; text-align: center; margin: 0;">v2.0.0</p>
            <p style="color: #475569; font-size: 0.65rem; text-align: center; margin: 4px 0 0 0;">© 2024 Kompresi Image</p>
            <div style="display: flex; justify-content: center; gap: 8px; margin-top: 8px;">
                <span style="color: #3b82f6; font-size: 0.6rem;">Huffman</span>
                <span style="color: #8b5cf6; font-size: 0.6rem;">LZW</span>
                <span style="color: #10b981; font-size: 0.6rem;">RLE</span>
            </div>
        </div>
    """, unsafe_allow_html=True)


# ================= MAIN CONTENT =================

if st.session_state.current_page == "Dashboard":
    st.markdown('<h1 class="page-title">Dashboard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Overview performa kompresi & kualitas citra</p>', unsafe_allow_html=True)
    
    st.markdown("""
        <div class="glass-card">
            <h3 style="color: #f8fafc; text-align: center; margin-bottom: 20px;">
                <i class="fas fa-cubes" style="color: #60a5fa;"></i>
                Algoritma yang Didukung
            </h3>
            <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px;">
                <div style="padding: 20px; background: rgba(59, 130, 246, 0.1); border-radius: 16px; text-align: center; border: 1px solid rgba(59, 130, 246, 0.2);">
                    <div style="font-size: 3rem; margin-bottom: 12px;">🌳</div>
                    <h3 style="color: #3b82f6; margin: 8px 0;">Huffman</h3>
                    <p style="color: #94a3b8; font-size: 0.85rem;">Huffman Coding</p>
                    <span class="badge badge-primary">Lossless</span>
                </div>
                <div style="padding: 20px; background: rgba(139, 92, 246, 0.1); border-radius: 16px; text-align: center; border: 1px solid rgba(139, 92, 246, 0.2);">
                    <div style="font-size: 3rem; margin-bottom: 12px;">📚</div>
                    <h3 style="color: #8b5cf6; margin: 8px 0;">LZW</h3>
                    <p style="color: #94a3b8; font-size: 0.85rem;">Lempel-Ziv-Welch</p>
                    <span class="badge badge-primary">Lossless</span>
                </div>
                <div style="padding: 20px; background: rgba(16, 185, 129, 0.1); border-radius: 16px; text-align: center; border: 1px solid rgba(16, 185, 129, 0.2);">
                    <div style="font-size: 3rem; margin-bottom: 12px;">🔄</div>
                    <h3 style="color: #10b981; margin: 8px 0;">RLE</h3>
                    <p style="color: #94a3b8; font-size: 0.85rem;">Run-Length Encoding</p>
                    <span class="badge badge-primary">Lossless</span>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_action1, col_action2, col_action3 = st.columns(3)
    with col_action1:
        if st.button("🚀 Mulai Kompresi", use_container_width=True, key="dash_compress"):
            st.session_state.current_page = "Kompresi"
            st.rerun()
    with col_action2:
        if st.button("📊 Lihat Matrix", use_container_width=True, key="dash_matrix"):
            st.session_state.current_page = "Matrix"
            st.rerun()
    with col_action3:
        if st.button("📈 Visualisasi", use_container_width=True, key="dash_graph"):
            st.session_state.current_page = "Grafik"
            st.rerun()


elif st.session_state.current_page == "Kompresi":
    st.markdown('<h1 class="page-title">Kompresi Gambar</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Upload gambar BMP untuk analisis performa kompresi real-time</p>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader("Pilih Gambar BMP", type=["bmp"], help="Format yang didukung: BMP (Bitmap)")
    
    if uploaded_file is not None:
        file_bytes = uploaded_file.read()
        orig_size_bytes = len(file_bytes)
        
        try:
            img = Image.open(io.BytesIO(file_bytes))
            width, height = img.size
            mode = img.mode
            arr_orig = np.array(img)
        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.stop()

        col_preview, col_info = st.columns([1, 1], gap="large")
        
        with col_preview:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("""<span class="badge badge-primary"><i class="fas fa-image"></i> Preview Asli</span>""", unsafe_allow_html=True)
            st.image(img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        
        with col_info:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            st.markdown("""<span class="badge badge-primary"><i class="fas fa-info-circle"></i> Informasi File</span>""", unsafe_allow_html=True)
            
            st.markdown(f"""
                <div style="margin-top: 16px;">
                    <h4 style="color: #f8fafc; margin-bottom: 4px;"><i class="fas fa-file" style="color: #60a5fa;"></i> {uploaded_file.name}</h4>
                </div>
                <div class="stats-grid">
                    <div class="stat-box"><div class="stat-value">{width}×{height}</div><div class="stat-label">Dimensi</div></div>
                    <div class="stat-box"><div class="stat-value">{mode}</div><div class="stat-label">Mode Warna</div></div>
                    <div class="stat-box"><div class="stat-value">{orig_size_bytes/1024:.1f}KB</div><div class="stat-label">Ukuran</div></div>
                    <div class="stat-box"><div class="stat-value">{width*height:,}</div><div class="stat-label">Total Piksel</div></div>
                </div>
            """, unsafe_allow_html=True)
            
            run_comp = st.button("⚡ Jalankan Kompresi", type="primary", use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        if run_comp:
            st.session_state.comp_results = {}
            st.session_state.uploaded_filename = uploaded_file.name
            st.session_state.orig_size_bytes = orig_size_bytes
            st.session_state.advanced_metrics = {}
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".bmp") as tmp_orig:
                tmp_orig.write(file_bytes)
                tmp_orig_path = tmp_orig.name

            algos = [
                ("Huffman", huffman_compress, huffman_decompress),
                ("LZW", lzw_compress, lzw_decompress),
                ("RLE", rle_compress, rle_decompress)
            ]

            for idx, (name, comp_fn, dec_fn) in enumerate(algos):
                status_text.markdown(f"""
                    <div class="glass-card" style="text-align: center; padding: 16px;">
                        <i class="fas fa-spinner fa-spin" style="color: #60a5fa; font-size: 1.5rem;"></i>
                        <p style="color: #f8fafc; margin-top: 8px;">Memproses {name}...</p>
                    </div>
                """, unsafe_allow_html=True)
                
                with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as tmp_comp:
                    tmp_comp_path = tmp_comp.name
                with tempfile.NamedTemporaryFile(delete=False, suffix=".bmp") as tmp_dec:
                    tmp_dec_path = tmp_dec.name

                try:
                    t0 = time.perf_counter()
                    comp_fn(tmp_orig_path, tmp_comp_path)
                    comp_time = (time.perf_counter() - t0) * 1000.0

                    t2 = time.perf_counter()
                    dec_fn(tmp_comp_path, tmp_dec_path)
                    dec_time = (time.perf_counter() - t2) * 1000.0

                    with open(tmp_comp_path, "rb") as f:
                        comp_bytes = f.read()
                    with open(tmp_dec_path, "rb") as f:
                        dec_bytes = f.read()

                    with Image.open(tmp_dec_path) as img_dec:
                        arr_dec = np.array(img_dec)
                    
                    metrics = calculate_metrics(arr_orig, arr_dec)
                    adv_metrics = calculate_advanced_metrics(arr_orig, arr_dec)

                    st.session_state.comp_results[name] = {
                        "comp_bytes": comp_bytes,
                        "dec_bytes": dec_bytes,
                        "comp_size": len(comp_bytes),
                        "comp_time": comp_time,
                        "dec_time": dec_time,
                        "mse": metrics["mse"],
                        "psnr": metrics["psnr"],
                        "reduction": ((orig_size_bytes - len(comp_bytes)) / orig_size_bytes) * 100
                    }
                    
                    st.session_state.advanced_metrics[name] = adv_metrics
                    
                except Exception as e:
                    st.error(f"Error {name}: {e}")
                finally:
                    if os.path.exists(tmp_comp_path): os.remove(tmp_comp_path)
                    if os.path.exists(tmp_dec_path): os.remove(tmp_dec_path)
                
                progress_bar.progress((idx + 1) / len(algos))

            if os.path.exists(tmp_orig_path): os.remove(tmp_orig_path)
            
            progress_bar.empty()
            status_text.empty()
            st.balloons()
        
        # Display Results
        if st.session_state.comp_results is not None:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("""<h2 style="color: #f8fafc; text-align: center; margin-bottom: 20px;"><i class="fas fa-trophy" style="color: #fbbf24;"></i> Hasil Kompresi</h2>""", unsafe_allow_html=True)
            
            best_algo = max(st.session_state.comp_results.keys(), key=lambda k: st.session_state.comp_results[k]["reduction"])
            
            cols = st.columns(3, gap="medium")
            
            algo_config = {
                "Huffman": {"color": "#3b82f6", "icon": "🌳"},
                "LZW": {"color": "#8b5cf6", "icon": "📚"},
                "RLE": {"color": "#10b981", "icon": "🔄"}
            }
            
            for idx, (name, res) in enumerate(st.session_state.comp_results.items()):
                with cols[idx]:
                    config = algo_config[name]
                    is_winner = name == best_algo
                    
                    st.markdown(f"""
                        <div class="glass-card {'winner-card' if is_winner else ''}">
                            <div style="text-align: center; margin-bottom: 16px;">
                                <div style="font-size: 2rem;">{config['icon']}</div>
                                <h3 style="color: {config['color']}; margin: 8px 0;">{name}</h3>
                                {'<span class="badge badge-success"><i class="fas fa-crown"></i> Terbaik</span>' if is_winner else ''}
                            </div>
                    """, unsafe_allow_html=True)
                    
                    st.markdown("""<p style="color: #94a3b8; font-size: 0.8rem; margin-bottom: 4px;"><i class="fas fa-code"></i> Hex View</p>""", unsafe_allow_html=True)
                    hex_dump = get_hex_dump(res["comp_bytes"])
                    st.code(hex_dump, language="text")
                    
                    st.markdown("""<p style="color: #94a3b8; font-size: 0.8rem; margin: 12px 0 4px 0;"><i class="fas fa-eye"></i> Hasil Dekompresi</p>""", unsafe_allow_html=True)
                    img_dec_pil = Image.open(io.BytesIO(res["dec_bytes"]))
                    st.image(img_dec_pil, width=120)
                    
                    ratio = st.session_state.orig_size_bytes / res["comp_size"] if res["comp_size"] > 0 else 1.0
                    
                    st.markdown(f"""
                        <div class="stats-grid">
                            <div class="stat-box"><div class="stat-value">{res['comp_size']/1024:.1f}KB</div><div class="stat-label">Ukuran</div></div>
                            <div class="stat-box"><div class="stat-value">{ratio:.1f}x</div><div class="stat-label">Rasio</div></div>
                            <div class="stat-box"><div class="stat-value">{res['reduction']:.1f}%</div><div class="stat-label">Reduksi</div></div>
                            <div class="stat-box"><div class="stat-value">{res['comp_time']:.1f}ms</div><div class="stat-label">Waktu</div></div>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    fn_base = os.path.splitext(st.session_state.uploaded_filename)[0]
                    col_d1, col_d2 = st.columns(2)
                    with col_d1:
                        st.download_button(label="💾 .bin", data=res["comp_bytes"], file_name=f"{fn_base}_{name}.bin", mime="application/octet-stream", use_container_width=True)
                    with col_d2:
                        st.download_button(label="🖼️ .bmp", data=res["dec_bytes"], file_name=f"{fn_base}_{name}_dec.bmp", mime="image/bmp", use_container_width=True)
                    
                    st.markdown('</div>', unsafe_allow_html=True)


elif st.session_state.current_page == "Matrix":
    st.markdown('<h1 class="page-title">Matrix & Metrik Evaluasi</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Confusion Matrix, Quality Metrics & Pixel Difference Analysis</p>', unsafe_allow_html=True)
    
    if st.session_state.advanced_metrics is None or len(st.session_state.advanced_metrics) == 0:
        st.info("💡 Silakan kompres gambar terlebih dahulu di halaman Kompresi Gambar untuk melihat Matrix & Metrik.")
    else:
        # Algorithm Selector
        st.markdown("""<div class="glass-card" style="text-align: center;"><h4 style="color: #f8fafc; margin: 0;"><i class="fas fa-microchip" style="color: #60a5fa;"></i> Pilih Algoritma untuk Analisis Matrix</h4></div>""", unsafe_allow_html=True)
        
        col_sel1, col_sel2, col_sel3 = st.columns([1, 2, 1])
        with col_sel2:
            selected_algo = st.radio(
                "",
                options=["🌳 Huffman", "📚 LZW", "🔄 RLE"],
                horizontal=True,
                key="matrix_algo_selector",
                index=["Huffman", "LZW", "RLE"].index(st.session_state.selected_algo_matrix) if st.session_state.selected_algo_matrix in ["Huffman", "LZW", "RLE"] else 0
            )
            
            algo_map = {"🌳 Huffman": "Huffman", "📚 LZW": "LZW", "🔄 RLE": "RLE"}
            algo_name = algo_map[selected_algo]
            st.session_state.selected_algo_matrix = algo_name
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        adv = st.session_state.advanced_metrics.get(algo_name)
        
        if adv and adv is not None:
            algo_colors = {"Huffman": "#3b82f6", "LZW": "#8b5cf6", "RLE": "#10b981"}
            color = algo_colors[algo_name]
            
            # Quality Gauges
            col_g1, col_g2, col_g3, col_g4 = st.columns(4)
            
            with col_g1:
                acc_val = float(adv.get('accuracy', 1.0)) * 100
                fig_gauge = create_metrics_gauge(acc_val, "Akurasi", 100, "#34d399" if acc_val >= 99.9 else "#fbbf24")
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            
            with col_g2:
                match_val = float(adv.get('pixel_match', 100))
                fig_gauge = create_metrics_gauge(match_val, "Piksel Identik", 100, "#60a5fa" if match_val >= 99.9 else "#fbbf24")
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            
            with col_g3:
                ssim_val = min(float(adv.get('ssim', 1.0)) * 100, 100)
                fig_gauge = create_metrics_gauge(ssim_val, "SSIM", 100, "#a78bfa")
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            
            with col_g4:
                corr_val = abs(float(adv.get('correlation', 1.0))) * 100
                fig_gauge = create_metrics_gauge(corr_val, "Korelasi", 100, "#fbbf24")
                st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Confusion Matrix
            st.markdown(f"""<h3 style="color: #f8fafc; margin-bottom: 16px;"><i class="fas fa-table-cells" style="color: {color};"></i> Confusion Matrix - {algo_name}</h3>""", unsafe_allow_html=True)
            
            col_cm1, col_cm2 = st.columns([3, 2])
            
            with col_cm1:
                cm = adv.get('confusion_matrix')
                labels = adv.get('labels', [])
                if cm is not None and len(labels) > 0:
                    fig_cm = create_confusion_matrix_heatmap(cm, labels, algo_name, color)
                    st.plotly_chart(fig_cm, use_container_width=True, config={'displayModeBar': False})
                else:
                    st.info("Confusion matrix tidak tersedia")
            
            with col_cm2:
                labels = adv.get('labels', [])
                if len(labels) > 0:
                    class_data = []
                    for i, label in enumerate(labels):
                        cm = adv.get('confusion_matrix')
                        support = int(cm[i].sum()) if cm is not None else 0
                        class_data.append({
                            "Kelas": label,
                            "Precision": f"{float(adv['precision'][i])*100:.1f}%",
                            "Recall": f"{float(adv['recall'][i])*100:.1f}%",
                            "F1-Score": f"{float(adv['f1_score'][i])*100:.1f}%",
                            "Support": f"{support:,}"
                        })
                    
                    df_class = pd.DataFrame(class_data)
                    st.dataframe(df_class, use_container_width=True, hide_index=True)
                
                accuracy_pct = float(adv.get('accuracy', 1.0)) * 100
                if accuracy_pct == 100:
                    quality_level = "🏆 Sempurna (Lossless)"
                    q_color = "#34d399"
                elif accuracy_pct >= 99.9:
                    quality_level = "✅ Sangat Baik"
                    q_color = "#60a5fa"
                else:
                    quality_level = "👍 Baik"
                    q_color = "#fbbf24"
                
                st.markdown(f"""
                    <div style="margin-top: 20px; padding: 16px; background: rgba({color.replace('#', '')}, 0.1); border-radius: 12px; border-left: 3px solid {q_color};">
                        <h4 style="color: {q_color}; margin: 0;">{quality_level}</h4>
                        <p style="color: #94a3b8; font-size: 0.85rem; margin-top: 8px;">Overall Accuracy: <b style="color: #f8fafc;">{accuracy_pct:.4f}%</b></p>
                    </div>
                """, unsafe_allow_html=True)
            
            # ================= PIXEL DIFFERENCE ANALYSIS - FULLY FIXED =================
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""<h3 style="color: #f8fafc; margin-bottom: 16px;"><i class="fas fa-map" style="color: {color};"></i> Pixel Difference Analysis - {algo_name}</h3>""", unsafe_allow_html=True)
            
            col_diff1, col_diff2 = st.columns(2)
            
            with col_diff1:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown(f"""<h4 style="color: #f8fafc; margin-bottom: 12px;"><i class="fas fa-heat" style="color: {color};"></i> Difference Map</h4>""", unsafe_allow_html=True)
                
                # SAFE diff map display
                diff_map = adv.get('diff_map')
                
                if diff_map is not None and isinstance(diff_map, np.ndarray) and diff_map.size > 0:
                    try:
                        # Create and display the heatmap
                        fig_diff = create_pixel_diff_heatmap(diff_map, algo_name, color)
                        
                        # Check if figure has data
                        if fig_diff is not None and len(fig_diff.data) > 0:
                            st.plotly_chart(fig_diff, use_container_width=True, config={'displayModeBar': False})
                        else:
                            # Fallback: show simple info
                            self._show_diff_fallback(adv, color)
                    except Exception as e:
                        st.warning(f"Tidak dapat menampilkan difference map interaktif. Menampilkan informasi alternatif.")
                        self._show_diff_fallback(adv, color)
                else:
                    self._show_diff_fallback(adv, color)
                
                st.markdown('</div>', unsafe_allow_html=True)
            
            with col_diff2:
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown(f"""<h4 style="color: #f8fafc; margin-bottom: 16px;"><i class="fas fa-chart-bar" style="color: {color};"></i> Statistik Perbedaan Piksel</h4>""", unsafe_allow_html=True)
                
                # Statistics display
                diff_stats = [
                    ("Perbedaan Maksimum", str(adv.get('max_diff', 0)), "#ef4444", "fa-arrow-up"),
                    ("Perbedaan Rata-rata", f"{float(adv.get('mean_diff', 0)):.4f}", "#fbbf24", "fa-arrows-up-down"),
                    ("Standar Deviasi", f"{float(adv.get('std_diff', 0)):.4f}", "#60a5fa", "fa-chart-simple"),
                    ("Piksel Identik", f"{float(adv.get('pixel_match', 100)):.2f}%", "#34d399", "fa-check-circle"),
                    ("MSE", f"{float(adv.get('mse', 0)):.6f}", "#a78bfa", "fa-square-root-variable"),
                ]
                
                # PSNR handling
                psnr_val = adv.get('psnr')
                if psnr_val == float('inf') or psnr_val is None:
                    psnr_str = "∞ dB"
                else:
                    psnr_str = f"{float(psnr_val):.2f} dB"
                diff_stats.append(("PSNR", psnr_str, "#f8fafc", "fa-signal"))
                
                diff_stats.extend([
                    ("SSIM", f"{float(adv.get('ssim', 1.0)):.6f}", "#10b981", "fa-image"),
                    ("Korelasi Pearson", f"{float(adv.get('correlation', 1.0)):.6f}", "#3b82f6", "fa-link")
                ])
                
                for label, value, stat_color, icon in diff_stats:
                    st.markdown(f"""
                        <div style="display: flex; justify-content: space-between; align-items: center; padding: 10px 12px; margin: 6px 0; background: rgba(255,255,255,0.03); border-radius: 8px; border-left: 3px solid {stat_color};">
                            <span style="color: #94a3b8; font-size: 0.85rem;"><i class="fas {icon}" style="color: {stat_color}; margin-right: 8px;"></i>{label}</span>
                            <span style="color: #f8fafc; font-weight: 600; font-size: 0.9rem;">{value}</span>
                        </div>
                    """, unsafe_allow_html=True)
                
                # Quality meter
                quality_pct = float(adv.get('pixel_match', 100))
                if quality_pct == 100:
                    q_color_meter = "#34d399"
                elif quality_pct >= 99:
                    q_color_meter = "#60a5fa"
                else:
                    q_color_meter = "#fbbf24"
                
                st.markdown(f"""
                    <div style="margin-top: 20px;">
                        <div style="display: flex; justify-content: space-between; margin-bottom: 8px;">
                            <span style="color: #94a3b8; font-size: 0.8rem;">
                                <i class="fas fa-battery-full" style="color: {q_color_meter};"></i> Quality Meter
                            </span>
                            <span style="color: {q_color_meter}; font-weight: 600; font-size: 0.8rem;">{quality_pct:.2f}%</span>
                        </div>
                        <div class="quality-meter">
                            <div class="quality-fill" style="width: {quality_pct}%; background: linear-gradient(90deg, {color}, {q_color_meter});"></div>
                        </div>
                    </div>
                """, unsafe_allow_html=True)
                
                st.markdown('</div>', unsafe_allow_html=True)
            
            # Distribution Histogram
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"""<h3 style="color: #f8fafc; margin-bottom: 16px;"><i class="fas fa-chart-area" style="color: {color};"></i> Distribusi Perbedaan Piksel</h3>""", unsafe_allow_html=True)
            
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            
            diff_hist = adv.get('diff_histogram')
            if diff_hist is not None and len(diff_hist) > 0:
                fig_hist = create_diff_histogram(diff_hist, algo_name, color)
                if fig_hist is not None and len(fig_hist.data) > 0:
                    st.plotly_chart(fig_hist, use_container_width=True, config={'displayModeBar': False})
                else:
                    st.info("Tidak dapat membuat histogram perbedaan")
            else:
                st.info("Data histogram tidak tersedia")
            
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.warning(f"Data metrik untuk {algo_name} tidak tersedia atau rusak. Silakan jalankan kompresi ulang.")


elif st.session_state.current_page == "Dataset":
    st.markdown('<h1 class="page-title">Analisis Dataset</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Batch testing performa kompresi pada dataset gambar BMP</p>', unsafe_allow_html=True)
    
    csv_path = "hasil_kompresi.csv"
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        run_batch = st.button("▶️ Jalankan Batch Testing", type="primary", use_container_width=True)
    
    if run_batch:
        dataset_dir = "bmp_dataset"
        if not os.path.exists(dataset_dir):
            st.error(f"❌ Folder `{dataset_dir}` tidak ditemukan!")
        else:
            files = [f for f in os.listdir(dataset_dir) if f.endswith(".bmp")]
            if not files:
                st.warning("⚠️ Tidak ada file .bmp di folder dataset.")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                os.makedirs("compressed", exist_ok=True)
                os.makedirs("decompressed", exist_ok=True)
                
                results = []
                total_files = len(files)
                
                for idx, file in enumerate(files):
                    status_text.markdown(f"""<div class="glass-card" style="text-align: center; padding: 16px;"><i class="fas fa-spinner fa-spin" style="color: #60a5fa;"></i> <span style="color: #f8fafc; margin-left: 8px;">{file}</span> <span style="color: #64748b;">({idx+1}/{total_files})</span></div>""", unsafe_allow_html=True)
                    
                    path = os.path.abspath(os.path.join(dataset_dir, file))
                    before = os.path.getsize(path)
                    
                    algos = [("RLE", rle_compress, rle_decompress, "RLE"), ("LZW", lzw_compress, lzw_decompress, "LZW"), ("Huffman", huffman_compress, huffman_decompress, "Huffman")]
                    
                    for name, comp_fn, dec_fn, suffix in algos:
                        out_bin = os.path.abspath(os.path.join("compressed", f"{os.path.splitext(file)[0]}_{suffix}.bin"))
                        out_dec = os.path.abspath(os.path.join("decompressed", f"{os.path.splitext(file)[0]}_{suffix}.bmp"))
                        
                        try:
                            t0 = time.perf_counter()
                            comp_fn(path, out_bin)
                            t_comp = (time.perf_counter() - t0) * 1000.0
                            
                            t1 = time.perf_counter()
                            dec_fn(out_bin, out_dec)
                            t_dec = (time.perf_counter() - t1) * 1000.0
                            
                            after = os.path.getsize(out_bin)
                            pct = ((before - after) / before) * 100
                            
                            results.append({"Gambar": file, "Algoritma": name, "Awal": before, "Akhir": after, "Persentase": pct, "Waktu_Kompresi": t_comp, "Waktu_Dekompresi": t_dec})
                        except Exception as e:
                            st.warning(f"Error: {file} - {name}: {e}")
                    
                    progress_bar.progress((idx + 1) / total_files)
                
                df_results = pd.DataFrame(results)
                df_results.to_csv(csv_path, index=False)
                
                status_text.empty()
                st.success(f"✅ Selesai! {total_files} gambar diproses.")
                st.balloons()
    
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        if "Rasio" not in df.columns:
            df["Rasio"] = df["Awal"] / df["Akhir"]
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("📁 Dataset belum tersedia. Silakan jalankan batch testing.")


elif st.session_state.current_page == "Grafik":
    st.markdown('<h1 class="page-title">Visualisasi Grafik</h1>', unsafe_allow_html=True)
    st.markdown('<p class="page-subtitle">Analisis visual interaktif perbandingan performa kompresi</p>', unsafe_allow_html=True)
    
    if st.session_state.comp_results is not None:
        algos_list = ["RLE", "LZW", "Huffman"]
        colors = ['#10b981', '#8b5cf6', '#3b82f6']
        
        ratios, reductions, times = [], [], []
        
        for a in algos_list:
            res = st.session_state.comp_results[a]
            ratios.append(st.session_state.orig_size_bytes / res["comp_size"] if res["comp_size"] > 0 else 1.0)
            reductions.append(res["reduction"])
            times.append(res["comp_time"])
        
        fig = make_subplots(rows=1, cols=3, subplot_titles=('<b>Rasio Kompresi</b>', '<b>Persentase Reduksi</b>', '<b>Waktu Kompresi</b>'))
        
        for i, (data, title) in enumerate([(ratios, "Rasio"), (reductions, "Reduksi"), (times, "Waktu")]):
            fig.add_trace(
                go.Bar(x=algos_list, y=data, marker=dict(color=colors, opacity=0.9),
                       text=[f"{d:.2f}x" if title == "Rasio" else f"{d:.1f}%" if title == "Reduksi" else f"{d:.1f} ms" for d in data],
                       textposition='outside'),
                row=1, col=i+1
            )
        
        fig.update_layout(showlegend=False, height=400, template="plotly_dark", paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        fig.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.08)')
        
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    else:
        st.info("💡 Silakan kompres gambar terlebih dahulu di halaman Kompresi Gambar.")


# Fallback function for diff map
def _show_diff_fallback(self, adv, color):
    """Show fallback display when diff map cannot be rendered."""
    pixel_match = float(adv.get('pixel_match', 100))
    max_diff = int(adv.get('max_diff', 0))
    
    # Create a simple visual representation
    fig, ax = plt.subplots(figsize=(6, 4), facecolor='#0a0a1a')
    ax.set_facecolor('#0a0a1a')
    
    # Create a simple bar showing pixel match
    categories = ['Piksel Identik', 'Piksel Berbeda']
    values = [pixel_match, 100 - pixel_match]
    bar_colors = [color, '#ef4444']
    
    bars = ax.barh(categories, values, color=bar_colors, height=0.4)
    ax.set_xlim(0, 100)
    
    # Add percentage labels
    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, f'{val:.2f}%', 
                va='center', color='white', fontsize=12, fontweight='bold')
    
    ax.set_title('Pixel Match Overview', color='white', fontsize=14, fontweight='bold', pad=15)
    ax.tick_params(colors='#94a3b8')
    ax.spines['bottom'].set_color('#334155')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#334155')
    ax.xaxis.grid(True, alpha=0.2, color='#334155')
    
    st.pyplot(fig)
    plt.close(fig)
    
    if max_diff == 0:
        st.success("✅ Tidak ada perbedaan piksel terdeteksi - Kompresi Lossless Sempurna!")
    else:
        st.info(f"ℹ️ Perbedaan maksimum: {max_diff} tingkat intensitas")


# Monkey-patch the fallback function
import types
_show_diff_fallback = types.MethodType(_show_diff_fallback, globals())


# ================= FOOTER =================
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
    <div style="text-align: center; padding: 20px; border-top: 1px solid rgba(255,255,255,0.05);">
        <p style="color: #64748b; font-size: 0.8rem; margin: 0;">
            <span style="color: #3b82f6;">🌳 Huffman</span> •
            <span style="color: #8b5cf6;">📚 LZW</span> •
            <span style="color: #10b981;">🔄 RLE</span>
        </p>
        <p style="color: #475569; font-size: 0.7rem; margin: 4px 0 0 0;">
            Kompresi Image © 2024 • Analisis Kompresi Citra
        </p>
    </div>
""", unsafe_allow_html=True)