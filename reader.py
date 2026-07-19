import requests
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter # импорт функции для разбиения текста на части, это для эмбеддинг-модели
import chromadb
chroma_client = chromadb.PersistentClient(path=r"C:\MachineLearning")  # создаем клиента для работы с базой данных ChromaDB
collection = chroma_client.get_or_create_collection(name="billy_final_v1") 

# Примечание: при проблемах с nomic-embed-text писать ollama rm nomic-embed-text а потом ollama pull nomic-embed-text

chat_history = [] # история чата т.е. сообщения мои + сообщения сетки


url = "http://localhost:11434/api/generate" # потом пригодится
def get_embeddings_batch(texts, batch_size=32):
    """Получаем эмбеддинги батчами"""
    url = "http://localhost:11434/api/embed"
    
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        
        payload = {
            "model": "nomic-embed-text",
            "input": batch  # ← список строк, не одна!
        }
        
        response = requests.post(url, json=payload, timeout=120)
        data = response.json()   
        # Ответ: {"embeddings": [[...], [...], ...]}
        all_embeddings.extend(data["embeddings"])
        
        print(f"✅ Батч {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1} готов")
    
    return all_embeddings


def get_embedding(text):
    """Эмбеддинг для ОДНОЙ строки. Обёртка над Ollama /api/embed."""
    url = "http://localhost:11434/api/embed"
    payload = {"model": "nomic-embed-text", "input": text}
    response = requests.post(url, json=payload, timeout=120)
    response.raise_for_status()
    data = response.json()
    return data["embeddings"][0]


if collection.count() > 0:
    print(f"⚠️ ВНИМАНИЕ: Коллекция уже содержит {collection.count()} документов. Это может привести к дублированию данных при добавлении новых фрагментов.")
else:
    print("⌛ Читаю файл...")
    loader = PyPDFLoader("book2.pdf")
    pages = loader.load()
    print("✅ Коллекция пуста, можно спокойно добавлять новые данные.")
    # НИЖЕ РАБОТА С КНИГОЙ: РЕЖЕМ НА ЧАНКИ, ПОЛУЧАЕМ ЭМБЕДДИНГИ И СОХРАНЯЕМ В БАЗУ ДАННЫХ (иными словами реализация RAG)
    full_text = "".join([page.page_content for page in pages])
    # точим ножницы
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, # размер чанка (куска) = 1000 символов
        chunk_overlap=250, 
        separators=["\n\n", "\n", ".", " ", ""] # Пытается резать по абзацам, потом по точкам
    )
    # режем текст на "чанки"
    chunks = text_splitter.split_text(full_text)
    print(f"✅ Книга разбита на {len(chunks)} фрагментов.")
    all_documents = [] # документ - фрагмент текста не эмбедднутый, т.е. просто текст да
    all_embeddings = [] # эмбеддинг каждого фрагмента
    all_ids = [] # айди каждого фрагмента
    for i, fragment in enumerate(chunks): 
        embedding = get_embedding(fragment)
        # Проверяем, что эмбеддинг не None, что это список и что он НЕ пустой
        if embedding and isinstance(embedding, list) and len(embedding) > 0:
            all_documents.append(fragment)
            all_embeddings.append(embedding)
            all_ids.append(f"id_{i}")
            print(f"✅ Реально добавлено: {len(all_documents)}/{len(chunks)}")
        else:
            # Если пришла пустота — мы об этом узнаем сразу
            print(f"⚠️ Пропуск фрагмента {i}: эмбеддинг пустой или битый")    
    # все 3 списка (документы эмбеддинги и айди) будут лежать в базе данных
            # ПРОВЕРКА ПЕРЕД ADD
    if len(all_embeddings) > 0:
        print(f"DEBUG: Тип первого эмбеддинга: {type(all_embeddings[0])}")
        print(f"DEBUG: Первый эмбеддинг (кусочек): {str(all_embeddings[0])[:100]}")
    print(f"DEBUG: Найдено документов: {len(all_documents)}")
    print(f"DEBUG: Найдено эмбеддингов: {len(all_embeddings)}")

    # Сначала проверяем, что списки не пустые, и только потом пишем в базу.
    if len(all_documents) == 0:
        print("!!! КРИТИЧЕСКАЯ ОШИБКА: Списки пустые. Цикл прошел вхолостую.")
        exit() # Останавливаем программу, чтобы не ловить IndexError

    collection.add(
        documents=all_documents,
        embeddings=all_embeddings,
        ids=all_ids
    )





def condense_question(history, current_input):
    if not history.strip():
        # Если истории еще нет, вообще ничего не трогаем и не тратим время
        return current_input

    url_chat = "http://localhost:11434/api/chat"
    
    # Формируем структуру сообщений для чат-эндпоинта
    messages = [
        {
            "role": "system",
            "content": (
                "Ты — системный модуль поисковой оптимизации. Твоя единственная задача — переписать ПОСЛЕДНИЙ ВОПРОС пользователя так, "
                "чтобы он стал понятен без чтения истории диалога. Заменяй местоимения (он, она, его, им) на конкретные имена из истории, к которым они относятся. "
                "Если в последнем вопросе пользователь ввел НОВОЕ имя персонажа, оставь его и ничего не меняй. "
                "Выведи ТОЛЬКО перефразированный вопрос. Никаких вступлений, пояснений и точек на конце."
            )
        },
        {
            "role": "user",
            "content": f"ИСТОРИЯ ДИАЛОГА:\n{history}\n\nПОСЛЕДНИЙ ВОПРОС ПОЛЬЗОВАТЕЛЯ: {current_input}"
        }
    ]

    payload_for_condensing = { 
        "model": "gemma2:9b",
        "messages": messages, # Передаем как чат
        "stream": False,
        "options": {
            "num_ctx": 4096, 
            "num_predict": 50,
            "temperature": 0.0  # Жесткий детерминизм
        }
    }

    try:
        response = requests.post(url_chat, json=payload_for_condensing, timeout=30)
        if response.status_code == 200:
            return response.json()['message']['content'].strip().replace('"', '')
        return current_input
    except Exception:
        return current_input

print("🤖 Чат готов! (напиши 'выход' для завершения)")

while True:
    user_input = input("\nТвой вопрос: ")

   
    if user_input.lower() in ['выход', 'exit', 'quit']: # ну это понятно
        break

    history_str = "\n".join(chat_history) 

    new_user_input = condense_question(history_str, user_input) # сжимаем вопрос, чтобы он был понятен без истории

    print(f"\n(лог)🔍 ОРИГИНАЛ: {user_input}")
    print(f"(лог)🎯ЗАПРОС ДЛЯ БАЗЫ: {new_user_input}\n")

    question_vector = get_embedding(new_user_input) # получаем эмбеддинг вопроса 

    results = collection.query(
        query_embeddings=[question_vector], # Ищем по вектору вопроса
        n_results=10                  # Берем 10 самых похожих фрагментов
    )
        # Извлекаем список текстов из результатов поиска
    retrieved_chunks = results['documents'][0] 

    # Склеиваем их в один блок текста через переносы строк
    context_for_prompt = "\n\n".join(retrieved_chunks)

    
    full_prompt = ( #полный промпт для модели, который включает в себя контекст книги, историю диалога и текущий вопрос
        f"КОНТЕКСТ ИЗ КНИГИ:\n{context_for_prompt}\n\n"
        f"ИСТОРИЯ ДИАЛОГА:\n{history_str}\n"
        f"User: {user_input}\n" 
        f"Instuctions: Используй ТОЛЬКО факты из предоставленного текста. Если чего-то нет в тексте — не выдумывай и не добавляй из своей памяти."
        f"Assistant:"
    )

    payload_for_llm = {  # ну это понятно, что мы отправляем на сервер
        "model": "gemma2:9b",
        "prompt": full_prompt,
        "system": "Ты — русский помощник. Отвечай только на русском языке, опираясь на контекст книги и историю чата.",
        "stream": False, # строчить по букве - нет, ждем полный ответ
        "options": {
            "num_ctx": 8192, 
            "num_predict": 1024,
            "temperature": 0.1 # чтоб меньше фигнёй страдала
        }
    }

    try:
        print("⌛ Языковая модель думает...") 
        response = requests.post(url, json=payload_for_llm, timeout=120) # ответ = риквестс.послать(адрес, джейсон=(см. словарь payload_for_llm), таймаут 120 секунд) 
        
        if response.status_code == 200:
            answer = response.json()['response']
            print(f"\n--- ОТВЕТ ---\n{answer}")
            
            # ЗАПОМИНАЕМ: добавляем вопрос и ответ в историю
            chat_history.append(f"User: {user_input}")
            chat_history.append(f"Assistant: {answer}")
            
        else:
            print(f"❌ Ошибка Ollama: {response.status_code}") # лоооол у кого-то гт210
    except Exception as e:
        print(f"❌ Ошибка связи: {e}") 