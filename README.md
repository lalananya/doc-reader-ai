# DOC Reader AI

# What ?
The system allows users to upload PDFs  extract their content, ask natural-language questions, and receive AI generated answers based on uploaded documents

A user should be able to - 
1. Upload one or multiple PDF docs
2. Extract text from PDFs
3. Split extracted text into smaller chunks
4. Generate Vector embeddings in a vector database
5. Store embeddings in vector database
6. Ask questios about upload documents
7. Retrieve relevant chunks based on the questions
8. Send retrieved context to an LLM
9. Generate an answer with references to the original document

A user upload a 200 page financial report and asks : 
What was the company's total revenue FY2025 ? 

Instead of sending all 200 pages to the LLMs, our system retrieves only the relevant sections and generates an answer using those questions.

This is the core idea behind RAG. 

**High Level Architecture**
                                User / Web Application
                    Upload documents • Ask questions • View answers


                                API Gateway / Backend (FastAPI)
                          Authentication • Document APIs • Query APIs


                [ workflow 1]                                    [ workflow 2]


                Document ingestion                              Query processing
            Upload → Extract → Chunk → Embed           Question → Embed → Retrieve → Generate

                                            
                Message Queue                                   Embedding Service
            Redis / RabbitMQ                                SentenceTransformers


                Object Storage                                      Vector Database
            Original PDFs – S3                                FAISS / Qdrant / Milvus


                Metadata Database                                   LLM
                PostgreSQL                                     Llama 3 / Ollama



There are two major workflows in the architecture, Ingestion pipeline and Question answering pipeline

# How ? 
[ workflow 1] = Ingestion pipeline
This pipeline executes, when user uploads the PDFs, 
1. Document Upload = User uploads the PDF, and backend validates file type, size and permissions.
2. Store original document = Store the PDF in S3, or equivalent AWS cloud storage, and we generate a unique document_id
3. Publish injestion event = Comes the queue part, that what next time has to be done, so we publish injestion event, sort of like a milestone queue that we are working with. So we publish the event to our queue, RabbitMQ,
data { documentId and storage location}
4. Extract Text = A python worker downloads the PDF from the location, and the extracts the text using pdfminer.six
5. Chunking = A python code again, split extracted text into smaller chunks, for example, 500 tokens with 50 token overlap
6. Generate Embedding = Sentence Transformer ( again a python lib), converts each chunk into a numerical vector which we call embeddings.
7. Store Vectors = Then we store the embeddings. into vector database (FAISS)
8. Update Document Status = Now when we saved the PDF in S3, we got the unique ID, and publish injestion event to queue, we save the  " |status | document_id | some meta info in PostgreSql "
And after this PostgreSQL status changes from PROCESSING to COMPLETED.


** Chunking - 

is important, because if we sent unchunked data as in 200 page document to LLM, for every question asked, it would be inefficient, because
it increases the inference cost
it increases response latency
it consumes a lot of token
the model may loose focus on relevant information

So whenever you feel the LLM is not answering properly or takes up a lot of time, you might need to check the chunking process or optimise it, and also retreival.

While chunking we prefer overlap, because Overlapping token preserve continuity between chunks.
Suppose an important sentence starts at the end of Chunk 1 and continues into Chunk 2, without overlap the context would be lost

** Embeddings -

Suppose we have this text:
The company generated revenue of ₹500 crore in FY2025. [ a chunked text]

Sentence Transformers, converts it into a vector : E(text) = [0.12, 0.45, -0.21, 0.78, \ldots]
something like this !, sort of like a parsed text, as we as engineers are more aware of parsing !
Embeddings are the numerical representations of the semantics meaning !

This vector represents the semantic meaning of the text.
We store the vector in FAISS ( which is a vector database ), You might have read somewhere about indexing 
when it comes to DB, and why we do it ?
Becasue FAISS indexes these numerical vectors for similarity search [ More about it later !]






..... to be continued
