# ArXiv Atlas — Architektura

```mermaid
flowchart LR
    ArXiv["arXiv OAI-PMH"] --> Sync["Pobieranie metadanych"]
    Sync --> Postgres["PostgreSQL"]
    Postgres --> Embedder["Qwen3-Embedding-0.6B"]
    Embedder --> PgVector["pgvector"]
    PgVector --> Topics["UMAP + HDBSCAN + c-TF-IDF"]
    Topics --> Postgres
    Postgres --> Ollama["Ollama (qwen3.5:4b)"]
    Ollama --> Postgres
    OpenAlex["OpenAlex API"] --> API["FastAPI"]
    Postgres --> API
    PgVector --> API
    Embedder --> API
    API --> Web["Dashboard"]
```

## Stack i modele

| Element | Technologia | Rola w systemie |
|---|---|---|
| **Pobieranie danych** | arXiv OAI-PMH (`arXivRaw`) | Pobiera prace z dowolnej kombinacji 155 kategorii arXiv w wznawialnych 30-dniowych oknach, zachowując prawdziwą datę pierwszej wersji publikacji. |
| **Baza relacyjna** | PostgreSQL 18 | Przechowuje metadane prac, checkpointy pobierania, zapisane atlasy różnych dziedzin, wykryte tematy, współrzędne mapy 2D oraz cache cytowań. |
| **Baza wektorowa** | pgvector (`halfvec` + HNSW) | Przechowuje 1024-wymiarowe wektory w półprecyzji i obsługuje semantyczne wyszukiwanie najbliższych sąsiadów w ok. 65 ms. |
| **Embeddingi** | Qwen3-Embedding-0.6B (GPU) | Zamienia tytuł i abstrakt każdej pracy (oraz zapytania użytkownika) w znormalizowany wektor znaczeniowy; raz policzone wektory są współdzielone między atlasami. |
| **Wykrywanie tematów** | UMAP + HDBSCAN + c-TF-IDF | Redukuje próbkę 100 tys. prac do 5D pod klasteryzację gęstościową (bez wciskania szumu na siłę) oraz do 2D pod mapę, wyznacza słowa kluczowe i przypisuje resztę prac głosowaniem 10 najbliższych sąsiadów. |
| **Nazywanie tematów** | Ollama (`qwen3.5:4b`, GPU CDI) | Tworzy zwięzłe nazwy akademickie ze słów kluczowych i tytułów prac; uruchamia się sekwencyjnie po zwolnieniu VRAM przez model embeddingów i natychmiast zwalnia kartę po zakończeniu. |
| **Cytowania** | OpenAlex API | Pobiera liczbę cytowań po oficjalnych DOI arXiv w paczkach po 50 prac przy sortowaniu tematu i cache'uje wynik w PostgreSQL na 14 dni. |
| **Serwer i frontend** | FastAPI + ES Modules / Canvas | Jeden lokalny proces (`127.0.0.1:8000`) uruchamia codzienne odświeżanie, budowanie nowych atlasów w tle oraz lekki ciemny dashboard bez kroku budowania (wykresy SVG + mapa 2D na `<canvas>`). |

## Ewaluacja (atlas Machine Learning — 429 395 prac, 448 tematów)

| Metryka | Wynik | Co oznacza |
|---|---|---|
| **Spójność słów (NPMI)** | średnia **0.319** / mediana **0.327** | Normalized Pointwise Mutual Information (skala −1..+1, `0` = losowo): słowa kluczowe tematu realnie współwystępują w abstraktach (typowe LDA/BERTopic: 0.05–0.18). |
| **Powtarzalność (ARI)** | **0.893** (przypisane) / 0.523 (całość) | Adjusted Rand Index (skala 0..1, `0` = podział losowy, `1` = identyczny): niezależne ziarna losowe odkrywają niemal te same klastry. |
| **Backtest (RLVR/GRPO)** | **Top 10 w 2025-02** → **#1 (8.5×)** w 2025-05 | Wykrył falę rozumowania po DeepSeek-R1 od razu, korzystając wyłącznie z danych historycznych bez wycieku przyszłości. |
| **Backtest (Mamba / LoRA)** | **Top 10 w 2024-03** (3.0×) / **#1 w 2022-05** (3.0×) | Trafnie wyłapał wcześniejsze fale w momencie ich przyspieszenia. |
| **Pełny refit 100 tys. prac** | **12 min**, szczyt **4.1 GB** RAM | Atomowa podmiana przypisań dla 429 tys. prac w jednej transakcji na laptopie z 14 GB RAM. |
