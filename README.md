<div align="center">

# 🛍️ AI B2B Seller Assistant with RAG

### 🚀 Generative AI Dashboard for B2B Marketplaces (IndiaMART / Alibaba Style)

Full-stack AI application built using **Streamlit + Gemini API + FAISS + RAG + Sentence Transformers**

</div>

---

## 📖 Overview

AI B2B Seller Assistant is an advanced Generative AI web application designed for B2B marketplaces like IndiaMART, Alibaba, and Udaan.

This tool helps sellers to:

* Generate professional product listings
* Get AI-based price suggestions
* Chat with AI sales advisor
* Upload product catalog PDF and ask questions (RAG)

This project demonstrates real-world usage of:

* Large Language Models (LLM)
* Prompt Engineering
* Vector Database (FAISS)
* Retrieval-Augmented Generation (RAG)
* Streamlit Dashboard UI

---

## 🌟 Features

---

### 📝 Product Listing Generator

Generate SEO optimized product title, description and tags.

Input

![Product Input](assets/product_input.png)

Output

![Product Output](assets/product_output.png)

---

### 💰 Price Suggestion AI

AI suggests realistic B2B price range with reasoning.

Input

![Price Input](assets/price_input.png)

Output

![Price Output](assets/price_output.png)

---

### 💬 AI Sales Chatbot

Chatbot that helps sellers with marketplace strategy.

Input

![Chat Input](assets/chat_input.png)

Output

![Chat Output](assets/chat_output.png)

---

### 📄 Catalog AI (RAG Pipeline)

Upload PDF catalog and ask questions using RAG.

Input

![RAG Input](assets/rag_input.png)

Output

![RAG Output](assets/rag_output.png)

---

## 🛠️ Tech Stack

* Python
* Streamlit
* Google Gemini API
* FAISS Vector Database
* Sentence Transformers
* PyPDF2
* dotenv

---

## ⚙️ Installation

Clone repository

```
git clone https://github.com/itzabr/ai-b2b-seller-assistant.git
cd ai-b2b-seller-assistant
```

Create virtual environment

```
python -m venv venv
venv\Scripts\activate
```

Install dependencies

```
pip install -r requirements.txt
```

Create .env file

```
GEMINI_API_KEY=your_api_key_here
```

Run project

```
streamlit run app.py
```

Open in browser

```
http://localhost:8501
```

---

## 🧠 RAG Workflow

1. Upload PDF
2. Extract text using PyPDF2
3. Split text into chunks
4. Create embeddings using Sentence Transformers
5. Store vectors in FAISS
6. Retrieve relevant chunks
7. Send context to Gemini
8. Generate final answer

---

## 🚀 Future Improvements

* Image based product listing
* Cloud database storage
* Export to Excel / CSV
* User authentication
* Deploy on cloud

---

## 👨‍💻 Author

Aditya Bhushan Rai
B.Tech CSE
AI / ML / SDE Enthusiast

GitHub: https://github.com/itzabr

---

⭐ If you like this project, give it a star!
