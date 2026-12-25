"""Web page to try the classifier: streamlit run app.py"""

import streamlit as st

from model import LABELS, build, load_split

st.set_page_config(page_title="Hate speech detector")


@st.cache_resource(show_spinner="Training the model. This takes about 10 seconds, once.")
def get_model():
    x_train, _, y_train, _ = load_split()
    return build().fit(x_train, y_train)


st.title("Hate speech detector")
st.write("Paste an English comment. The model sorts it into one of three groups.")

text = st.text_area("Comment", max_chars=1000)
if st.button("Check", type="primary"):
    if not text.strip():
        st.warning("Write a comment first.")
    else:
        chances = get_model().predict_proba([text])[0]
        best = chances.argmax()
        st.subheader(LABELS[best].capitalize())
        for label, chance in zip(LABELS.values(), chances):
            st.progress(float(chance), text=f"{label}: {chance:.0%}")

st.caption(
    "The model is wrong about 1 time in 9, and it finds only half of real hate speech. "
    "Use it to help a person decide, not to decide alone."
)
