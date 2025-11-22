from tokenizer.tokenizer import Tokenizer

corpus_path =  "datasets/corpus.txt"
print("----------------Corpus loading-------------------")

with open(corpus_path,'r', encoding='utf-8') as f:
    text = f.read()
print(f"Corpus loaded successfully with the total character : {len(text)}")

tok = Tokenizer()
vocab_size = 16000
tok.train(text, vocab_size=vocab_size, verbose=True)


print("training Completed....")
print(f"The number of merges are {len(tok.merges)}")
print(f"The number of special tokens are {tok.special_tokens}")

save_path = 'tokenizer.json'
tok.save(save_path)
print(f'The tokenizer is saved to the path {save_path}')


sample = "Hello My Name IS Ayush Neupane"
encoded = tok.encode(sample)
decoded = tok.decode(encoded)

print("\n----Test----")
print("Sample:", sample)
print("Encoded:", encoded)
print('decoded: ', decoded)

  