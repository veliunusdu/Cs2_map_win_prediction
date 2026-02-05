import streamlit as st
import pandas as pd
import sys
import os

# Tahmin motorunu import edebilmek icin path ayari
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from scripts.inference import CS2Predictor

# --- AYARLAR ---
st.set_page_config(page_title="CS2 Predictor AI", page_icon="🔫", layout="centered")

# --- MODELI YUKLE (Cache kullanarak hizlandiriyoruz) ---
@st.cache_resource
def load_predictor():
    return CS2Predictor()

try:
    predictor = load_predictor()
except Exception as e:
    st.error(f"Sistem yüklenirken hata oluştu: {e}")
    st.stop()

# --- ARAYUZ ---
st.title("🔫 CS2 Pro Match Predictor")
st.markdown("Yapay zeka (XGBoost) destekli kazanma olasılığı hesaplayıcı.")
st.divider()

# Input Alani (2 Kolon)
col1, col2 = st.columns(2)

with col1:
    team_list = sorted(list(predictor.valid_teams))
    team_a = st.selectbox("🅰️ Takım A", team_list, index=team_list.index("Vitality") if "Vitality" in team_list else 0)

with col2:
    # Ayni takimi secmesin diye filtreleyelim (Opsiyonel ama sik olur)
    team_b = st.selectbox("🅱️ Takım B", team_list, index=team_list.index("FaZe") if "FaZe" in team_list else 1)

map_list = sorted(list(predictor.valid_maps))
selected_map = st.selectbox("🗺️ Harita", map_list, index=map_list.index("mirage") if "mirage" in map_list else 0)

# --- TAHMIN BUTONU ---
if st.button("Analiz Et 🚀", type="primary", use_container_width=True):
    if team_a == team_b:
        st.warning("Lütfen iki farklı takım seçin.")
    else:
        with st.spinner("Model istatistikleri karşılaştırıyor..."):
            result = predictor.predict(team_a, team_b, selected_map)
        
        if "error" in result:
            st.error(result["error"])
        else:
            # Sonuclari Al
            p_a = result["win_prob_team_a"]
            p_b = result["win_prob_team_b"]
            
            # --- SONUC KARTI ---
            st.markdown("### 🏆 Tahmin Sonucu")
            
            # Kazananı belirle
            winner = team_a if p_a > p_b else team_b
            win_prob = max(p_a, p_b)
            
            # Metrikler
            c1, c2, c3 = st.columns([1, 2, 1])
            with c1:
                st.metric(label=team_a, value=f"%{p_a*100:.1f}")
            with c2:
                # Ortada Progress Bar
                st.progress(p_a)
                st.caption(f"Favori: **{winner}** (Güven: %{win_prob*100:.1f})")
            with c3:
                st.metric(label=team_b, value=f"%{p_b*100:.1f}")

            # --- TOP FACTORS (NEDEN?) ---
            st.divider()
            st.subheader("🔍 Neden Bu Sonuç?")
            st.info("Modelin kararını etkileyen faktörler (A Takımına göre farklar):")
            
            deltas = result["details"]["deltas"]
            
            # Faktörleri gösterelim
            # Delta > 0 ise A takımı daha iyi, < 0 ise B takımı daha iyi
            
            factors = {
                "Genel Winrate Farkı": deltas["delta_overall_winrate"],
                "Harita Winrate Farkı": deltas["delta_map_winrate"],
                "Harita Tecrübesi (Maç)": deltas["delta_map_matches"],
                "Son Maçtan Beri (Gün)": deltas["delta_days_since"]
            }
            
            for label, value in factors.items():
                # Renklendirme mantığı
                if abs(value) < 0.01: 
                    color = "off" # Nötr
                    symbol = "⚪"
                elif value > 0:
                    color = "green" # A iyi
                    symbol = "🟢 A Takımı Avantajı"
                else:
                    color = "red" # B iyi (A icin kotu)
                    symbol = "🔴 B Takımı Avantajı"
                
                # Formatlama
                if "Winrate" in label:
                    val_str = f"{value*100:+.1f}%"
                else:
                    val_str = f"{value:+.1f}"
                    
                st.write(f"**{label}:** {val_str}  --->  {symbol}")

