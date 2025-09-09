import asyncio
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from app.crud import document as doc_crud, vector as vec_crud
from app.schemas.document import DocumentChunkCreate
from app.utils.database import AsyncSessionLocal
from .state import MedExplainState
from .tools import extract_text_from_image, create_embeddings
# from app.external_services.gemini_service import gemini_service
from app.external_services.gemini_service import gemini_service

import uuid

# --- NODE IMPLEMENTATIONS ---

async def ocr_processing_node(state: MedExplainState) -> MedExplainState:
    print("--- Running OCR Node ---")
    image_bytes = state["uploaded_image"]
    extracted_text = extract_text_from_image.invoke({"image_bytes": image_bytes})
    if not extracted_text:
        return {**state, "error_state": "OCR failed to extract text."}
    return {**state, "extracted_text": extracted_text}

async def document_embedding_node(state: MedExplainState) -> MedExplainState:
    print("--- Running Embedding Node ---")
    session_id = uuid.UUID(state["session_id"])
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(state["extracted_text"])

    embeddings = await asyncio.to_thread(create_embeddings.invoke, {"text_chunks": chunks})

    async with AsyncSessionLocal() as db:
        for i, chunk in enumerate(chunks):
            chunk_data = DocumentChunkCreate(
                session_id=session_id,
                chunk_text=chunk,
                embedding=embeddings[i],
                chunk_order=i
            )
            await doc_crud.create_document_chunk(db, chunk_data)

    return {**state, "document_chunks": chunks, "embeddings_created": True}

async def retrieval_node(state: MedExplainState) -> MedExplainState:
    print("--- Running Retrieval Node ---")
    question = state.get("optimized_question") or state["user_question"]
    session_id = uuid.UUID(state["session_id"])
    async with AsyncSessionLocal() as db:
        retrieved_chunks = await vec_crud.vector_similarity_search(db, query=question, session_id=session_id)
    return {**state, "retrieved_chunks": retrieved_chunks}

async def relevance_grading_node(state: MedExplainState) -> MedExplainState:
    print("--- Running Grading Node ---")
    question = state["user_question"]
    documents = [chunk['text'] for chunk in state["retrieved_chunks"]]

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a grader assessing relevance of a retrieved document to a user question."),
        ("user", "Retrieved document: \n\n {document} \n\n User question: {question} \n\n Grade the document as 'relevant' or 'irrelevant'. Respond with only a single word."),
    ])
    grader = prompt | gemini_service.llm | StrOutputParser()

    # Grade each document
    grades = await grader.abatch([{"document": d, "question": question} for d in documents])
    
    if any(grade.lower() == "relevant" for grade in grades):
        print("--- Grading Result: RELEVANT ---")
        return {**state, "retrieval_grade": "relevant"}
    else:
        print("--- Grading Result: IRRELEVANT ---")
        return {**state, "retrieval_grade": "irrelevant"}

async def query_optimization_node(state: MedExplainState) -> MedExplainState:
    print("--- Running Query Optimization Node ---")
    question = state["user_question"]
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a query optimization expert. Your goal is to rewrite a user's question to be more effective for a vector database search over a medical report."),
        ("user", "The original question is: '{question}'. Please rewrite it to be more specific and include potential medical terms that might be in the report. Respond with only the rewritten question."),
    ])
    optimizer = prompt | gemini_service.llm | StrOutputParser()
    optimized_question = await optimizer.ainvoke({"question": question})

    return {**state, "optimized_question": optimized_question, "optimization_attempts": state["optimization_attempts"] + 1}

async def answer_generation_node(state: MedExplainState) -> MedExplainState:
    print("--- Running Answer Generation Node ---")
    question = state["user_question"]
    context = "\n\n".join([chunk['text'] for chunk in state["retrieved_chunks"]])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are MedExplain Bot, an AI assistant that explains medical reports in simple, patient-friendly language. Use only the provided context from the medical report to answer the user's question. Do not add any information that is not in the context. Start your answer by directly addressing the question. At the end, add a clear disclaimer: 'Disclaimer: This is an AI-generated explanation and not medical advice. Please consult with your healthcare provider for any medical concerns.'"),
        ("user", "Context from the report:\n\n{context}\n\nMy question is: {question}"),
    ])
    
    generator = prompt | gemini_service.llm | StrOutputParser()
    explanation = await generator.ainvoke({"context": context, "question": question})

    sources = [f"chunk_{i}" for i, _ in enumerate(state["retrieved_chunks"])]
    return {**state, "explanation": explanation, "sources_used": sources}