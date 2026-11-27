
from litellm import acompletion


AI_BASE_URL="http://localhost:1234/v1"
MODEL_NAME="openai/qwen2.5-7b-instruct"


async def calling_llm(context_chunks: list[str], query: str):
    context_text = "\n\n".join(context_chunks)
    messages = [
        {
            "role": "system",
            "content": "Answer the user's question using only the provided context, discard unrelated context."
        },
        {
            "role": "user",
            "content": f"Context:\n{context_text}\n\nQuestion: {query}"
        }
    ]
    response = await acompletion(
        model=MODEL_NAME,
        api_base=AI_BASE_URL,
        api_key="local",
        messages=messages        
    )
    assistant_message = response.choices[0].message  # type: ignore
    return assistant_message