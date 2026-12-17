from math import sqrt

def add_vectors(vec1: list[float], vec2: list[float]) -> list[float]:
    if len(vec1)!=len(vec2):
        raise ValueError("the vectors must be in the smae lenght")
    else:
        sum=[]
        for i in range(len(vec1)):
            sum.append(vec1[i]+vec2[i])
        return sum


def subtract_vectors(vec1: list[float], vec2: list[float]) -> list[float]:
    if len(vec1)!=len(vec2):
            raise ValueError("the vectors must be in the smae lenght")
    else:
        sum=[]
        for v1,v2 in zip(vec1,vec2):
            sum.append(v1-v2)
        return sum

def dot(vec1: list[float], vec2: list[float]) -> float:
    if len(vec1)!=len(vec2):
                raise ValueError("the vectors must be in the smae lenght")
    dot=[]
    for v1,v2 in zip(vec1,vec2):
        dot.append(v1*v2)
    return sum(dot)

def euclidean_norm(vec:list[float])->float:
     return sqrt(sum([v**2 for v in vec]))

def cosine_similarity(vec1: list[float], vec2: list[float]) -> float:
    if len(vec1)!=len(vec2):
                raise ValueError("the vectors must be in the smae lenght")
    return dot(vec1, vec2) / (euclidean_norm(vec1) * euclidean_norm(vec2))





if __name__=="__main__":
    print("========Testing======")
    vec1=[0.5, -0.2,  0.8]
    vec2=[0.1,  0.9, -0.3]
    print(add_vectors(vec1,vec2))
    print(subtract_vectors(vec1,vec2))
    print(dot(vec1,vec2))
    print(cosine_similarity(vec1,vec2))
