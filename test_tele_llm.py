from src.tele_llm import TeleLLMManager

prompt = "Explain the role of near-RT RIC in O-RAN in simple terms."
llm = TeleLLMManager()
answer = llm.generate(prompt, max_new_tokens=160)
print(answer)
llm.unload()