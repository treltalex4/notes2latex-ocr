from data.tokenizer import LaTeXTokenizer, EOS_ID
tok = LaTeXTokenizer.load("data_cache/tokenizer.json")
ids = tok.encode("$$x=1$$", max_len=20)
print(ids, EOS_ID, EOS_ID in ids)  # EOS должен быть в конце
