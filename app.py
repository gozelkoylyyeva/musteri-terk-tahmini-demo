import streamlit as st
from model import profile, customer_frame, campaign, load_or_train, probability, THRESHOLD

st.set_page_config(page_title="Müşteri Terk Tahmini", page_icon="📊", layout="centered")
st.title("Müşteri Terk Tahmini")
st.caption("YBS 4015 · Kalibre edilmiş XGBoost")

@st.cache_resource(show_spinner=False)
def get_model():
    return load_or_train()

# Hazır profiller tek tıklamayla tüm girişleri değiştirir.
def select_profile(new):
    st.session_state.update(profile(new))
    st.session_state["auto_total"] = True
    st.session_state.pop("result",None)

def clear_result():
    st.session_state.pop("result",None)

if "tenure" not in st.session_state:
    select_profile(True)

labels = {
    "Yes":"Var", "No":"Yok", "Month-to-month":"Aylık", "One year":"1 yıllık", "Two year":"2 yıllık",
    "Fiber optic":"Fiber optik", "DSL":"DSL", "Female":"Kadın", "Male":"Erkek",
    "Electronic check":"Elektronik çek", "Mailed check":"Posta çeki",
    "Bank transfer (automatic)":"Otomatik banka transferi", "Credit card (automatic)":"Otomatik kredi kartı"
}
def choice(label, key, options):
    return st.selectbox(label, options, key=key, format_func=lambda x: labels.get(x,x),
                        on_change=clear_result)

with st.spinner("Model hazırlanıyor. İlk açılışta birkaç dakika sürebilir."):
    try:
        model, source = get_model()
    except Exception as e:
        st.error("Model açılamadı. Kurulum ve model sürümü için OKU_BENI dosyasına bakın.")
        st.exception(e)
        st.stop()

a,b = st.columns(2)
a.button("Yeni müşteri", on_click=select_profile,args=(True,),use_container_width=True)
b.button("Sadık müşteri",on_click=select_profile,args=(False,),use_container_width=True)

with st.container(border=True):
    st.subheader("Müşteri bilgileri")
    one,two = st.columns(2)
    with one:
        st.number_input("Müşterilik süresi (ay)",min_value=0,max_value=72,step=1,key="tenure",on_change=clear_result)
        choice("Sözleşme türü","Contract",["Month-to-month","One year","Two year"])
        choice("Teknik destek","TechSupport",["No","Yes"])
    with two:
        st.number_input("Aylık fatura ($)",min_value=0.0,max_value=200.0,step=1.0,key="MonthlyCharges",on_change=clear_result)
        choice("İnternet türü","InternetService",["DSL","Fiber optic","No"])
        choice("Çevrimiçi güvenlik","OnlineSecurity",["No","Yes"])
    if st.session_state.InternetService == "No":
        st.caption("İnternet hizmeti olmayan müşterilerde internet eklentileri otomatik olarak yok kabul edilir.")

    with st.expander("Diğer müşteri bilgileri"):
        c,d = st.columns(2)
        with c:
            choice("Cinsiyet","gender",["Female","Male"])
            st.selectbox("65 yaş ve üzeri",[0,1],key="SeniorCitizen",
                        format_func=lambda x: "Evet" if x else "Hayır",on_change=clear_result)
            choice("Partner","Partner",["No","Yes"])
            choice("Bakmakla yükümlü kişi","Dependents",["No","Yes"])
            choice("Telefon hizmeti","PhoneService",["No","Yes"])
            choice("Birden fazla hat","MultipleLines",["No","Yes"])
            choice("Kağıtsız faturalama","PaperlessBilling",["No","Yes"])
        with d:
            choice("Çevrimiçi yedekleme","OnlineBackup",["No","Yes"])
            choice("Cihaz koruması","DeviceProtection",["No","Yes"])
            choice("TV yayını","StreamingTV",["No","Yes"])
            choice("Film yayını","StreamingMovies",["No","Yes"])
            choice("Ödeme yöntemi","PaymentMethod",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
            st.checkbox("Toplam ücreti otomatik hesapla",key="auto_total",on_change=clear_result)
            if st.session_state.auto_total:
                st.caption(f"Tahmini toplam ücret: ${st.session_state.tenure * st.session_state.MonthlyCharges:,.2f}")
            else:
                st.number_input("Toplam ücret ($)",min_value=0.0,step=10.0,key="TotalCharges",on_change=clear_result)
        st.caption("Hazır profiller örnektir. Otomatik toplam ücret, aylık ücret × ay sayısı varsayımıdır; gerçek toplamı düzenleyebilirsiniz.")

    if st.button("Terk riskini hesapla",type="primary",use_container_width=True):
        values = dict(st.session_state)
        if values["auto_total"]:
            values["TotalCharges"] = values["tenure"] * values["MonthlyCharges"]
        try:
            p = probability(model,customer_frame(values))
            st.session_state["result"] = p
        except Exception as e:
            st.error("Tahmin hesaplanamadı.")
            st.exception(e)

if "result" in st.session_state:
    p = st.session_state["result"]
    st.subheader("Tahmin sonucu")
    score,status = st.columns(2)
    score.metric("Terk olasılığı",f"%{p*100:.1f}")
    status.metric("Risk durumu","Riskli" if p >= THRESHOLD else "Düşük risk")
    st.progress(p)
    st.caption("Sınıflandırma eşiği: %20")
    action,gain = campaign(p)
    if action == "Temas kurma":
        st.info("Önerilen işlem: Temas kurma")
    else:
        st.success(f"Önerilen işlem: {action}")
    st.caption(f"Varsayımsal beklenen net fayda: {gain:.2f} $ · Kampanya kararı ekonomik kurala göre hesaplanır; risk sınıfıyla aynı değildir.")
    with st.expander("Kampanya kararı nasıl veriliyor?"):
        st.write("Proje varsayımları: müşteri marjı 100 $, düşük maliyetli temas 2 $ ve %5 etki, kişisel teklif 5 $ ve %10 etki. En yüksek beklenen net fayda tercih edilir. Gerçek kampanya etkisi ölçülmemiştir.")
else:
    st.info("Müşteri bilgilerini seçin ve terk riskini hesaplayın.")

st.caption(f"Model: {source} · Eğitim amacıyla hazırlanmıştır.")
