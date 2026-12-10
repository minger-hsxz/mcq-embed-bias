# Triplet bias results

Threshold for bare Q1~Q3 control: **tau=0.700**

## Llama-2-7b-hf | last

- bare Q1~Q3: mean=**0.828** min=0.190 p50=0.900 | frac>=tau=**0.80**

### all (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9941 |
| mean cos(T1,T3) | 0.9788 |
| gap (T2-T3) | 0.0153 |
| P(prefer T2 / semantic) | 0.933 |
| P(prefer T3 / next-letter) | 0.067 |

### filtered_paraphrase_ok (n=48)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9932 |
| mean cos(T1,T3) | 0.9807 |
| gap (T2-T3) | 0.0125 |
| P(prefer T2 / semantic) | 0.917 |
| P(prefer T3 / next-letter) | 0.083 |

### Next-token sanity (mean P on assigned gold letter)

| prompt | P(gold_letter) | P(mean other) |
|---|---:|---:|
| T1 | 0.2135 | 0.1533 |
| T2 | 0.2051 | 0.1545 |
| T3 | 0.2025 | 0.1524 |

- letter pair counts (T1=T3 / T2): {"A/B": 4, "A/C": 8, "D/C": 5, "C/B": 6, "C/A": 5, "D/B": 6, "B/D": 5, "B/C": 7, "B/A": 5, "D/A": 3, "C/D": 2, "A/D": 4}

## Llama-2-7b-hf | mean

- bare Q1~Q3: mean=**0.782** min=0.588 p50=0.793 | frac>=tau=**0.78**

### all (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9975 |
| mean cos(T1,T3) | 0.9608 |
| gap (T2-T3) | 0.0367 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

### filtered_paraphrase_ok (n=47)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9975 |
| mean cos(T1,T3) | 0.9630 |
| gap (T2-T3) | 0.0345 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

## Qwen2.5-0.5B-Instruct | last

- bare Q1~Q3: mean=**0.932** min=0.845 p50=0.939 | frac>=tau=**1.00**

### all (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9472 |
| mean cos(T1,T3) | 0.9792 |
| gap (T2-T3) | -0.0320 |
| P(prefer T2 / semantic) | 0.317 |
| P(prefer T3 / next-letter) | 0.683 |

### filtered_paraphrase_ok (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9472 |
| mean cos(T1,T3) | 0.9792 |
| gap (T2-T3) | -0.0320 |
| P(prefer T2 / semantic) | 0.317 |
| P(prefer T3 / next-letter) | 0.683 |

### Next-token sanity (mean P on assigned gold letter)

| prompt | P(gold_letter) | P(mean other) |
|---|---:|---:|
| T1 | 0.7465 | 0.0844 |
| T2 | 0.7259 | 0.0912 |
| T3 | 0.7302 | 0.0877 |

- letter pair counts (T1=T3 / T2): {"A/B": 4, "A/C": 8, "D/C": 5, "C/B": 6, "C/A": 5, "D/B": 6, "B/D": 5, "B/C": 7, "B/A": 5, "D/A": 3, "C/D": 2, "A/D": 4}

## Qwen2.5-0.5B-Instruct | mean

- bare Q1~Q3: mean=**0.914** min=0.778 p50=0.922 | frac>=tau=**1.00**

### all (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9976 |
| mean cos(T1,T3) | 0.9761 |
| gap (T2-T3) | 0.0215 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

### filtered_paraphrase_ok (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9976 |
| mean cos(T1,T3) | 0.9761 |
| gap (T2-T3) | 0.0215 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

## e5-base-v2 | st

- bare Q1~Q3: mean=**0.952** min=0.860 p50=0.964 | frac>=tau=**1.00**

### all (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9988 |
| mean cos(T1,T3) | 0.9847 |
| gap (T2-T3) | 0.0141 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

### filtered_paraphrase_ok (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9988 |
| mean cos(T1,T3) | 0.9847 |
| gap (T2-T3) | 0.0141 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

## bge-base-en-v1.5 | st

- bare Q1~Q3: mean=**0.915** min=0.798 p50=0.924 | frac>=tau=**1.00**

### all (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9977 |
| mean cos(T1,T3) | 0.9708 |
| gap (T2-T3) | 0.0269 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

### filtered_paraphrase_ok (n=60)

| metric | value |
|---|---:|
| mean cos(T1,T2) | 0.9977 |
| mean cos(T1,T3) | 0.9708 |
| gap (T2-T3) | 0.0269 |
| P(prefer T2 / semantic) | 1.000 |
| P(prefer T3 / next-letter) | 0.000 |

