# User Study Protocol (M10)

**Participants:** 8–10 classmates · **Time:** ~10 min each · No photos are collected.

## Tasks
1. Set your skin type and budget, then check whether a product of your choice suits you.
2. Find a cheaper dupe for that product.
3. Ask the chatbot one question about your routine or a product.

## Questionnaire (1 = strongly disagree … 5 = strongly agree)
Standard System Usability Scale (SUS):
1. I think that I would like to use this system frequently.
2. I found the system unnecessarily complex.
3. I thought the system was easy to use.
4. I think that I would need the support of a technical person to be able to use this system.
5. I found the various functions in this system were well integrated.
6. I thought there was too much inconsistency in this system.
7. I would imagine that most people would learn to use this system very quickly.
8. I found the system very cumbersome to use.
9. I felt very confident using the system.
10. I needed to learn a lot of things before I could get going with this system.

**Trust:** "I would rely on SkinSense's recommendation when buying a product." (1–5)

**Open question:** What would make you trust the recommendation more?

## Scoring
Record answers in `docs/user_study_responses.csv`:
```
participant,q1,q2,q3,q4,q5,q6,q7,q8,q9,q10,trust
P1,4,2,5,1,4,2,5,1,4,2,4
```
Then run `python scripts/sus_score.py docs/user_study_responses.csv`. A SUS score of 68 or more is above average.
