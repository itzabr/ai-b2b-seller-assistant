import os
import streamlit as st
from dotenv import load_dotenv
from google import genai
import faiss
import numpy as np
import PyPDF2
from sentence_transformers import SentenceTransformer

# -------------------------------------------------------------------
# Page Configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="AI B2B Seller Assistant",
    page_icon="🛍️",
    layout="wide"
)

# -------------------------------------------------------------------
# Environment Validation & Setup
# -------------------------------------------------------------------
load_dotenv()
api_key = os.environ.get("GEMINI_API_KEY")

if not api_key:
    st.error("🚨 GEMINI_API_KEY not found in environment variables. Please set it in a .env file.")
    st.stop()

# Initialize Gemini Client
client = genai.Client(api_key=api_key)

# -------------------------------------------------------------------
# Helper Functions
# -------------------------------------------------------------------

@st.cache_resource
def load_embedding_model():
    """Load the sentence transformer model for local embeddings."""
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()

def get_embeddings(texts):
    """Generate embeddings for a list of strings."""
    return embedding_model.encode(texts)

def extract_text_from_pdf(file):
    """Read full text from an uploaded PDF file."""
    reader = PyPDF2.PdfReader(file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

def chunk_text(text, chunk_size=300, overlap=50):
    """Split text into smaller overlapping chunks for RAG."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks

# -------------------------------------------------------------------
# AI Feature Functions
# -------------------------------------------------------------------

def generate_product_listing(product_name, features, category):
    prompt = f"""You are an expert B2B copywriter and SEO specialist for online marketplaces (like IndiaMART).
Generate a high-converting, professional product listing for the following item:

Product Name: {product_name}
Category: {category}
Features: {features}

Please provide the output strictly formatted as follows using Markdown:
### 🛒 Professional Product Title
(Catchy and keyword-rich)

### 📝 SEO Optimized Description
(Detailed, highlighting B2B benefits, structured, professional tone)

### 🏷️ Search Tags
(5 optimized search tags, comma separated)

### 📣 Marketing Text
(Short persuasive pitch for bulk B2B buyers)
"""
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    return response.text

def get_price_suggestion(product_name, features, category):
    prompt = f"""You are an expert B2B pricing analyst and market researcher.
Provide a logical and structured price suggestion for the following B2B product:

Product Name: {product_name}
Category: {category}
Features: {features}

Please provide the output strictly formatted as follows using Markdown:
### 💰 Suggested Price Range
(Realistic B2B estimation, considering bulk wholesale orders)

### 📊 Reason for Price
(Key factors influencing this specific price range)

### 📈 Market Analysis
(Brief explanation of the current market demand, raw material costs typical for this, or competition for this type of product)
"""
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    return response.text

def chat_with_bot(user_message, chat_history):
    prompt = "You are a professional B2B seller assistant. You expertly advise users on improving listings, increasing marketplace sales, writing SEO descriptions, finding the best tags, and general B2B business growth.\n\n"
    # Provide last few messages for reasonable context memory
    for msg in chat_history[-6:]: 
        role = "User" if msg["role"] == "user" else "Assistant"
        prompt += f"{role}: {msg['content']}\n"
    
    prompt += f"User: {user_message}\nAssistant:"
    
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    return response.text

def answer_catalog_question(user_query, context):
    prompt = f"""You are a helpful B2B assistant. Answer the user's question based ONLY on the provided PDF Catalog Context.

Catalog Context:
{context}

User Question: {user_query}

If the context contains the answer, provide a clear, professional response.
If the answer is not in the context, explicitly state: "I cannot find the answer in the uploaded catalog." Do not hallucinate products.
"""
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    return response.text

# -------------------------------------------------------------------
# Main UI App
# -------------------------------------------------------------------
st.title("🛍️ AI B2B Seller Assistant")
st.markdown("Unlock the power of Generative AI to boost your wholesale and B2B marketplace presence.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📝 Product Generator",
    "💰 Price Suggestion",
    "💬 AI Chatbot",
    "📄 Catalog AI (RAG)"
])

# ------------- TAB 1: Product Generator -------------
with tab1:
    st.header("Generate Optimized Product Listings")
    st.markdown("Instantly create professional SEO descriptions, titles, and marketing pitches.")
    
    col1, col2 = st.columns(2)
    with col1:
        p_name = st.text_input("Product Name", placeholder="e.g., Industrial Steel Pipes")
        p_cat = st.text_input("Category", placeholder="e.g., Construction Materials")
    with col2:
        p_feat = st.text_area("Features (Comma separated)", placeholder="e.g., Rust-proof, 3mm thickness, ISI certified")
        
    if st.button("Generate Listing", type="primary"):
        if p_name and p_cat and p_feat:
            with st.spinner("AI is crafting your listing..."):
                try:
                    listing_output = generate_product_listing(p_name, p_feat, p_cat)
                    st.success("Successfully generated!")
                    st.markdown(listing_output)
                except Exception as e:
                    st.error(f"Error generating content: {e}")
        else:
            st.warning("Please fill out all fields before generating.")

# ------------- TAB 2: Price Suggestion -------------
with tab2:
    st.header("Intelligent Price Suggestions")
    st.markdown("Get data-driven wholesale pricing estimates based on product features.")
    
    col1, col2 = st.columns(2)
    with col1:
        price_name = st.text_input("Product Name", key="price_name")
        price_cat = st.text_input("Category", key="price_cat")
    with col2:
        price_feat = st.text_area("Features", key="price_feat")
        
    if st.button("Suggest Price", type="primary"):
        if price_name and price_cat and price_feat:
            with st.spinner("Analyzing market data..."):
                try:
                    price_output = get_price_suggestion(price_name, price_feat, price_cat)
                    st.success("Analysis complete!")
                    st.markdown(price_output)
                except Exception as e:
                    st.error(f"Error generating price: {e}")
        else:
            st.warning("Please fill out all fields.")

# ------------- TAB 3: Seller Chatbot -------------
with tab3:
    st.header("B2B Sales Advisor")
    st.markdown("Ask anything about increasing sales, B2B negotiation, or marketplace algorithms.")
    
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input("E.g., How can I rank higher on search results?")
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)
        
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    bot_response = chat_with_bot(user_input, st.session_state.chat_history)
                    st.markdown(bot_response)
                    st.session_state.chat_history.append({"role": "assistant", "content": bot_response})
                except Exception as e:
                    st.error(f"Error: {e}")

# ------------- TAB 4: Catalog AI (RAG) -------------
with tab4:
    st.header("Chat with your PDF Catalog (RAG)")
    st.markdown("Upload your product brochures or spec sheets and ask questions directly.")
    
    # Initialize session state for RAG
    if "faiss_index" not in st.session_state:
        st.session_state.faiss_index = None
    if "pdf_chunks" not in st.session_state:
        st.session_state.pdf_chunks = None
        
    uploaded_file = st.file_uploader("Upload Product Catalog (PDF)", type=["pdf"])
    
    if uploaded_file:
        if st.button("Process & Index Catalog"):
            with st.spinner("Reading PDF and building Vector Database..."):
                try:
                    text = extract_text_from_pdf(uploaded_file)
                    if not text.strip():
                        st.error("Could not extract any text from the PDF.")
                    else:
                        chunks = chunk_text(text)
                        embeddings = get_embeddings(chunks)
                        
                        # Set up FAISS Index
                        dimension = embeddings.shape[1]
                        index = faiss.IndexFlatL2(dimension)
                        index.add(np.array(embeddings).astype('float32'))
                        
                        st.session_state.faiss_index = index
                        st.session_state.pdf_chunks = chunks
                        st.success(f"Indexed {len(chunks)} chunks of text successfully!")
                except Exception as e:
                    st.error(f"Error processing PDF: {e}")

    st.divider()
    
    rag_query = st.text_input("Ask a question about the uploaded catalog:")
    if rag_query:
        if st.session_state.faiss_index is None:
            st.warning("Please upload and process a catalog first.")
        else:
            with st.spinner("Searching Vector DB and querying Gemini..."):
                try:
                    # 1. Embed query
                    query_embedding = get_embeddings([rag_query])
                    
                    # 2. Search FAISS
                    k = 3 # top 3 relevant chunks
                    D, I = st.session_state.faiss_index.search(np.array(query_embedding).astype('float32'), k)
                    
                    # 3. Build context
                    relevant_chunks = [st.session_state.pdf_chunks[i] for i in I[0] if i >= 0 and i < len(st.session_state.pdf_chunks)]
                    context = "\n---\n".join(relevant_chunks)
                    
                    # 4. Prompt LLM
                    rag_answer = answer_catalog_question(rag_query, context)
                    
                    st.markdown("### Answer")
                    st.info(rag_answer)
                    
                    with st.expander("🔍 View Retrieved Context Chunks"):
                        for idx, chunk in enumerate(relevant_chunks):
                            st.markdown(f"**Chunk {idx+1}:**")
                            st.caption(chunk)
                except Exception as e:
                    st.error(f"Error during RAG sequence: {e}")