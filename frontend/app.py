import streamlit as st
from backend.llm_answer import answer_query

st.title("Enterprise RAG Assistant")

query = st.text_input("Ask a question about your documents:")

if st.button("Submit"):
    response = answer_query(query)
    st.write(response)