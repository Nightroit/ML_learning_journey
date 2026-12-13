from sentence_transformers import SentenceTransformer
import re
import numpy as np

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

paragraph = ["The weather forecast predicted heavy rain tomorrow afternoon. Quantum computers can solve certain problems faster than classical machines. My neighbor’s dog barks every evening at exactly 7:15. Stock prices for technology companies rose slightly last week. Bananas are a good source of potassium according to nutritionists. The new software update fixed several minor bugs in the interface. Ancient Romans built extensive road networks across their empire. She prefers tea over coffee in the morning. The average temperature on Mars is far below freezing. Local libraries often host community events on weekends.", "The local park has become a popular gathering place for residents on weekends. Families often arrive early in the morning to claim picnic tables near the playground. Children spend hours on the swings and slides while their parents relax nearby. In the afternoon, people spread blankets on the grass and share food with friends and neighbors. As evening approaches, many stay to enjoy the cooler air and watch the sun set behind the trees. The park’s well-maintained paths and open spaces make it an ideal spot for community activities throughout the day."]
separators = r'[.?!;:…—–\n]+'

def coherence_score_calculator(paragraph): 
    sentences = re.split(separators, paragraph)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Encode the sentences into embeddings
    embeddings = model.encode(sentences, normalize_embeddings=True)

    # Now compute pairwise similarities on the embeddings
    similarities = model.similarity(embeddings, embeddings)
    similarities_np = similarities.numpy()

    n = similarities.shape[0]
    off_diagonal_scores = []

    for i in range(n):
        for j in range(n):
            if i != j:          # skip diagonal
                off_diagonal_scores.append(similarities[i][j].item())

    coherence_score = sum(off_diagonal_scores) / len(off_diagonal_scores)
    return coherence_score

print(coherence_score_calculator(paragraph[0]))
print(coherence_score_calculator(paragraph[1]))