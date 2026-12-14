import streamlit as st

# Şimdilik tüm kartlar İSPARK ana sitesine gider; sistem adresleri belli olunca "url" alanlarını güncelleyin.
# Gerçek ortamda tıklama, kurumsal kimlik sağlayıcısı (AD FS / Azure AD vb.) üzerinden
# SSO ile otomatik oturum açacak; bu test sürümünde yalnızca akış canlandırılıyor.
UYGULAMALAR = [
    {"ad": "Kurumsal E-posta", "aciklama": "Outlook web erişimi", "grup": "Ofis", "url": "https://ispark.istanbul"},
    {"ad": "İK Portalı", "aciklama": "Bordro, izin, eğitim kayıtları", "grup": "İnsan Kaynakları", "url": "https://ispark.istanbul"},
    {"ad": "Elektronik Belge Yönetimi", "aciklama": "EBYS — resmi yazışmalar", "grup": "Ofis", "url": "https://ispark.istanbul"},
    {"ad": "Canias ERP", "aciklama": "Satın alma, stok, finans", "grup": "Kurumsal", "url": "https://ispark.istanbul"},
    {"ad": "Logo", "aciklama": "Muhasebe ve finans", "grup": "Kurumsal", "url": "https://ispark.istanbul"},
    {"ad": "QlikView Raporlar", "aciklama": "Yönetim raporları ve panolar", "grup": "Raporlama", "url": "https://ispark.istanbul"},
    {"ad": "Jira", "aciklama": "Talep ve proje takibi", "grup": "Bilgi Sistemleri", "url": "https://ispark.istanbul"},
    {"ad": "BT Destek Talebi", "aciklama": "Arıza / yetki / donanım talebi", "grup": "Bilgi Sistemleri", "url": "https://ispark.istanbul"},
    {"ad": "CloudOffix", "aciklama": "Operasyon uygulamaları", "grup": "Operasyon", "url": "https://ispark.istanbul"},
    {"ad": "Saha Yönetimi", "aciklama": "Otopark saha uygulamaları", "grup": "Operasyon", "url": "https://ispark.istanbul"},
]


def uygulama_butonu(u, etiket="Aç", key=None, genis=False):
    """URL tanımlıysa yeni sekmede açar; değilse test uyarısı gösterir."""
    if u.get("url"):
        st.link_button(etiket, u["url"], use_container_width=genis)
    elif st.button(etiket, key=key, use_container_width=genis):
        st.toast(f"{u['ad']}: SSO bağlantısı test sürümünde henüz tanımlı değil.")
