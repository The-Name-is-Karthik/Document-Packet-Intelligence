## **Document Packet Intelligence & Evidence Retrieval** 

# **Introduction** 

This engineering challenge is designed to evaluate how you approach complex AI engineering problems that closely resemble the kind of systems we build in production. 

Unlike traditional coding assignments, **there is no single correct solution** . We have intentionally left many implementation decisions open so that you can demonstrate your engineering judgement, experimentation methodology, and problem-solving ability. 

We are significantly more interested in **how you think** than **how much code you write** . 

This challenge is intended to evaluate: 

- Problem solving ability 

- Engineering thinking 

- System design 

- Model selection and experimentation 

- Evaluation methodology 

- Performance optimization 

- Technical reasoning 

- Communication of engineering decisions 

# **Objective** 

Build a **Document Packet Intelligence System** capable of understanding a packet containing multiple independent documents. 

Your solution should be capable of: 

1. Detecting document boundaries. 

2. Grouping pages belonging to the same document. 

3. Classifying document types. 

4. Converting each document into a structured representation suitable for downstream processing. 

5. Retrieving the most relevant evidence for a given query. 

The objective is **not** to build a chatbot or conversational assistant. 

The objective is to build the document intelligence layer that enables accurate understanding and retrieval. 

# **Development Dataset** 

For development and experimentation, use the following public dataset: 

##### **DocSplit v2** 

https://huggingface.co/nutrientdocs/doc-split-v2 

You may use the provided training and validation data. 

Final evaluation will be performed on a **hidden dataset** that will not be shared beforehand. 

# **Technology Freedom** 

You are free to use: 

- Any programming language 

- Any open-source framework 

- Any machine learning approach 

- Any OCR engine 

- Any embedding model 

- Any retrieval strategy 

- Any database 

- Any vector database 

- Any open-source libraries or frameworks 

##### There is **no preferred technology stack** . 

Choose the technologies that best support your design and justify every major engineering decision. 

# **Restrictions** 

The purpose of this challenge is to evaluate your engineering ability rather than your ability to locate an existing benchmark solution. 

Therefore, your submitted solution **must not rely on** : 

- Models or checkpoints specifically trained for the **DocSplit** or **DocSplit v2** benchmark. 

- End-to-end solutions that directly solve document packet splitting or the complete challenge without meaningful engineering or adaptation. 

- Commercial Document AI services or APIs that already perform the required tasks as a complete solution. 

General-purpose pretrained models are allowed. 

Examples include (but are not limited to): 

- OCR engines 

- Embedding models 

- General vision models 

- General language models 

- Detection models 

- Retrieval models 

The expectation is that these components are integrated into **your own engineering solution** , rather than using a benchmark-specific model that already solves the challenge. 

# **Stage 1 — Document Packet Intelligence** 

### **Goal** 

Given a packet containing multiple independent documents, automatically: 

- Detect document boundaries. 

- <mark>Overall computational resource requirements</mark> 

- Group pages into individual documents. 

- Predict the document type. 

- Produce confidence scores for each prediction. 

### **Example** 

#### **Input** 

```
Packet.pdf
```

```
Page 1
```

```
Page 2
```

```
Page 3
```

```
Page 4
```

```
Page 5
```

```
Page 6
Page 7
Page 8
Page 9
```

#### **Expected Output** 

```
Document A
Pages : 1–3
Type  : Invoice
```

```
Document B
Pages : 4–6
Type  : Resume
```

```
Document C
Pages : 7–9
Type  : Passport
```

### **Expected Deliverables** 

Describe: 

- Overall approach 

- Models used 

- Algorithms used 

- Alternative approaches considered 

- Why the final approach was selected 

Benchmark your solution using appropriate metrics. 

Suggested metrics include: 

- Boundary Precision 

- Boundary Recall 

- Boundary F1 

- Page Grouping Accuracy 

- Classification Accuracy 

- Inference Latency 

- Memory Usage 

- Model Size 

Additional metrics may be included if appropriate. 

# **Stage 2 — Document Structuring** 

After identifying individual documents, convert each document into a structured representation suitable for downstream retrieval. 

The representation is intentionally left open. 

Possible formats include: 

- Markdown 

- JSON 

- XML 

- Custom schema 

Your representation should preserve as much semantic and structural information as possible. 

Examples include: 

- Titles 

- Headings 

- Sub-headings 

- Paragraphs 

- Lists 

- Tables 

- Figures 

- Page references 

- Metadata 

- Logical document hierarchy 

The objective is to produce a representation that can effectively support retrieval. 

### **Expected Deliverables** 

Describe: 

- Structure generation methodology 

- Metadata schema 

- Chunking strategy 

- Storage format 

- Why these design decisions were made 

Benchmark your solution using metrics that you believe best represent the quality of your structured output. 

Include any performance measurements that you consider relevant. 

# **Stage 3 — Evidence Retrieval** 

Build a retrieval engine capable of finding the most relevant supporting evidence for a given user query. 

The objective is **not** to generate conversational answers. 

Instead, your system should retrieve the most relevant supporting information. 

For every query, your system should return: 

- Relevant evidence 

- Document identifier 

- Page reference 

- Relevance or confidence score 

The retrieval methodology is entirely your choice. 

### **Expected Deliverables** 

Describe: 

- Retrieval architecture 

- Embedding strategy 

- Ranking methodology 

- Scoring methodology 

Benchmark your solution using suitable Information Retrieval metrics. 

Suggested metrics include: 

- Recall@1 

- Recall@3 

- Recall@5 

- Precision@1 

- Precision@5 

- Mean Reciprocal Rank (MRR) 

- nDCG 

- Average Retrieval Latency 

- • Indexing Time 

Include: 

- Failure cases 

- False positives 

- False negatives 

- Potential improvements 

# **Resource Efficiency** 

Resource efficiency is an important evaluation criterion. 

Candidates should consider the trade-offs between: 

- Accuracy 

- Latency 

- Memory usage 

- Model size 

- Computational resources 

- • Scalability 

A solution that achieves comparable performance while requiring fewer computational resources is generally preferred over a significantly larger or more resource-intensive solution. 

Please include the resource requirements of your final solution as part of your benchmark report. 

# **Deliverables** 

Please submit the following: 

### **1. Source Code** 

Well-organized and documented source code. 

### **2. Docker Environment** 

Provide a Docker or Docker Compose configuration that allows the solution to be reproduced. 

### **3. README** 

Include: 

- Installation steps 

- Dependencies 

- Setup instructions 

- Execution instructions 

### **4. Architecture Diagram** 

Illustrate the complete system architecture. 

### **5. Technical Report** 

Maximum 10 pages. 

Include: 

- Problem understanding 

- System architecture 

- Design decisions 

- Experimental methodology 

- Benchmark results 

- Error analysis 

- Future improvements 

### **6. Benchmark Reports** 

Submit benchmark reports for each stage. 

The reports should include: 

#### **Stage 1** 

- Boundary Detection Metrics 

- Classification Metrics 

- Performance Metrics 

#### **Stage 2** 

- Structure Generation Metrics 

- Processing Statistics 

- Performance Metrics 

#### **Stage 3** 

- Retrieval Metrics 

- Performance Metrics 

- Error Analysis 

### **7. Sample Outputs** 

Include representative outputs from all three stages demonstrating the capabilities of your solution. 

# **Technical Questionnaire** 

Please answer the following questions as part of your technical report. 

#### **1. Problem Understanding** 

How did you break down the problem? Briefly explain your overall approach and why you structured the solution that way. 

#### **2. Design Decisions** 

What were the three most important technical decisions you made, and why did you choose them over the alternatives you considered? 

#### **3. Technology Selection** 

What models, frameworks, libraries, or algorithms did you use? Explain why you selected them and what alternatives you evaluated. 

#### **4. Evaluation Methodology** 

How did you evaluate your solution? Why did you choose those metrics, and what do they tell you about your system? 

#### **5. Failure Analysis** 

What are the biggest limitations or failure cases of your solution? Include examples and explain why they occur. 

#### **6. Resource & Performance Analysis** 

Describe the computational resources required by your solution. If you needed to significantly reduce resource usage while maintaining acceptable performance, what would you change? 

#### **7. Trade-offs** 

What trade-offs did you consciously make during development (for example, accuracy vs. speed or simplicity vs. complexity)? Why were these trade-offs appropriate? 

#### **8. Future Improvements** 

If you had two additional weeks to work on this project, what would you improve first, and why? 

#### **9. AI Usage Declaration** 

Describe how AI-assisted tools (such as ChatGPT, Claude, Cursor, GitHub Copilot, etc.) were used during this challenge. Which parts of the solution represent your own engineering decisions and experimentation? 

# **Technical Discussion** 

Candidates shortlisted after submission will participate in a technical discussion. 

The discussion will primarily focus on: 

- Engineering decisions 

- Design trade-offs 

- Model selection 

- Benchmark methodology 

- Failure analysis 

- Scalability 

- Production considerations 

Candidates should be prepared to explain and justify the major decisions made throughout the project. 

# **Final Note** 

There is **no preferred solution** for this challenge. 

The strongest submissions are not necessarily those with the highest benchmark scores. We place significant value on thoughtful engineering, well-justified technical decisions, objective evaluation, clear technical communication, and the ability to reason about trade-offs. 

A well-designed and carefully evaluated solution is preferred over an unnecessarily complex implementation. 

We encourage candidates to experiment, iterate, benchmark, and justify their decisions throughout the development process. We look forward to understanding not only **what** you built, but also **why** you built it that way. 

