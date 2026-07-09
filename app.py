import streamlit as st
import pandas as pd
import plotly.express as px
from pypdf import PdfReader
from google import genai
from google.genai import types

# 1. Page Configuration
st.set_page_config(
    page_title="Financial RAG Studio",
    layout="wide"
)

st.title("Enterprise Financial Document RAG Analyzer")
st.write("Extract unstructured text from corporate disclosures, build multi-layer context blocks, and execute targeted compliance auditing routines.")

# 2. Sidebar Configuration for System Authentication
st.sidebar.header("System Authentication")
api_key = st.sidebar.text_input("Enter Gemini API Key (Starts with AIzaSy):", type="password")

st.sidebar.markdown("""
### Document RAG Pipeline:
1. Document Parsing: Extracts text data layers from uploaded financial PDFs.
2. Context Text Splitting: Splits massive texts into structured paragraph arrays.
3. Relevant Text Mining: Filters content blocks containing explicit targets.
4. Generative Audit Run: Feeds extracted context arrays into the generative layer.
""")

st.write("---")

# 3. In-Memory Document Ingestion Pipeline
st.subheader("1. Ingest Corporate Document Asset")
uploaded_file = st.file_uploader("Upload an unstructured corporate financial statement or report (PDF format):", type=["pdf"])

extracted_text = ""
if uploaded_file is not None:
    try:
        pdf_reader = PdfReader(uploaded_file)
        total_pages = len(pdf_reader.pages)
        
        # Aggregate raw strings across all page arrays
        page_texts = []
        for i in range(total_pages):
            page_text = pdf_reader.pages[i].extract_text()
            if page_text:
                page_texts.append(page_text)
                
        extracted_text = "\n".join(page_texts)
        st.success(f"Document parsing complete! Successfully processed {total_pages} structural pages.")
        
        with st.expander("Preview Extracted Raw Text Sample (First 1000 Characters)"):
            st.text(extracted_text[:1000] + "...")
            
    except Exception as e:
        st.error(f"PDF Ingestion Pipeline Failure: {e}")

# 4. Search and Retrieval Vector Space Controls
st.write("---")
st.subheader("2. Context Retrieval & Keyword Metrics Extraction")
search_term = st.text_input("Enter keyword constraint to track text occurrence distribution:", value="revenue")

if extracted_text:
    # Analytical Feature Engineering: Split document into semantic paragraphs
    paragraphs = [p.strip() for p in extracted_text.split("\n\n") if p.strip()]
    
    # Calculate word frequency metrics to feed dynamic analytics graph
    occurrences = [p for p in paragraphs if search_term.lower() in p.lower()]
    
    st.write(f"Found {len(occurrences)} direct contextual paragraphs matching the term '{search_term}'.")
    
    # Build structural analytics dataframe to feed chart component
    metrics_df = pd.DataFrame({
        "Metric Classification": ["Total Document Segments", f"Target '{search_term}' Matches"],
        "Count": [len(paragraphs), len(occurrences)]
    })
    
    fig = px.bar(
        metrics_df,
        x="Metric Classification",
        y="Count",
        title="Document Context Segmentation Volume Analysis",
        template="plotly_dark"
    )
    st.plotly_chart(fig, use_container_width=True)

# 5. Generative Retrieval-Augmented Audit Layer
st.write("---")
st.subheader("3. Execute Retrieval-Augmented Compliance Auditing")
audit_prompt = st.text_area(
    "Enter your compliance or data summary audit question:",
    value="What are the key financial performance values, liabilities, or risks mentioned in this text data?"
)

if st.button("Run Document RAG Synthesis Loop"):
    if not api_key:
        st.error("Please provide a valid Gemini API key starting with 'AIzaSy' in the sidebar configuration.")
    elif not extracted_text:
        st.warning("Please upload a target financial report PDF document before running the model synthesis routine.")
    elif not audit_prompt.strip():
        st.warning("Please input a valid audit question parameter.")
    else:
        with st.spinner("Compiling contextual data subsets, configuring model parameters, and generating report..."):
            try:
                # Initialize native Google GenAI SDK interface
                client = genai.Client(api_key=api_key)
                
                # Build context window payload structure manually (RAG Core Concept)
                structured_context = f"""
                You are a Senior Corporate Financial Auditor and Risk Compliance Analyst.
                Review the following verified document context snippet extracted from the corporate report:
                
                --- START DOCUMENT SOURCE CONTEXT ---
                {extracted_text[:120000]}
                --- END DOCUMENT SOURCE CONTEXT ---
                
                Using ONLY the facts listed directly within the source context block above, formulate a comprehensive response answering the user question.
                If the source text does not contain data required to fulfill the answer, explicitly state that the specific details are missing from the document ledger.
                Present your findings using markdown table layouts and clean bullet point structures without using any emojis, symbols, or decorative icons.
                """
                
                # Execute inference using the production-ready gemini-2.5-flash base platform
                response = client.models.generate_content(
                    model='gemini-2.5-flash',
                    contents=audit_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=structured_context,
                        temperature=0.2
                    )
                )
                
                st.success("Generative Document Synthesis Routine Executed Successfully!")
                st.write("### AI Audit Discovery Report")
                st.markdown(response.text)
                
            except Exception as e:
                st.error(f"Generative Ingestion Node Failure: {e}")