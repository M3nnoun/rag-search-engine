from itertools import chain

semantic = ["S1", "S2"]
keyword = ["K2", "K3","F","K4", "K5","K6","K7","K8","K9","K10"]

for item in chain(semantic, keyword):
    print(item)
    print("-------")