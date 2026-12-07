# python3 hard_math.py evals/math/hard.jsonl
import json, sys, math, itertools
R = []
def p(id, q, a):
    R.append({"id": "hard/" + id, "q": q, "a": str(a)})

n = sum(1 for i in range(1, 10001) if (i % 7 == 0 or i % 11 == 0) and i % 13)
p("incl", "How many integers from 1 to 10000 inclusive are divisible by 7 or by 11 but not by 13?", n)
p("digits", "What is the sum of the decimal digits of 2^100?", sum(map(int, str(2 ** 100))))

def change(t, coins):
    w = [1] + [0] * t
    for c in coins:
        for v in range(c, t + 1): w[v] += w[v - c]
    return w[t]
p("change", "In how many different ways can you make 100 cents using any number of pennies (1), nickels (5), dimes (10) and quarters (25)? Order does not matter.", change(100, [1, 5, 10, 25]))
p("powmod", "What is the remainder when 7^2024 is divided by 1000?", pow(7, 2024, 1000))
p("paths", "A robot walks on a grid from the bottom-left corner to the top-right corner of a 6 by 8 rectangle of unit squares, moving only one unit right or one unit up at each step. How many different paths can it take?", math.comb(14, 6))
p("divisors", "How many positive divisors does 7560 have?", sum(1 for d in range(1, 7561) if 7560 % d == 0))
crt = next(x for x in range(1, 10 ** 6) if x % 7 == 3 and x % 11 == 5 and x % 13 == 8)
p("crt", "What is the smallest positive integer that leaves remainder 3 when divided by 7, remainder 5 when divided by 11, and remainder 8 when divided by 13?", crt)
p("digsum", "How many four-digit positive integers have digits that add up to 20?", sum(1 for i in range(1000, 10000) if sum(map(int, str(i))) == 20))
p("zeros", "How many zeros are at the end of the decimal representation of 1000! (1000 factorial)?", sum(1000 // 5 ** k for k in range(1, 6)))
primes = [i for i in range(2, 200) if all(i % d for d in range(2, int(i ** 0.5) + 1))]
p("primes", "What is the sum of all prime numbers less than 200?", sum(primes))
f = [0, 1]
for _ in range(98): f.append(f[-1] + f[-2])
p("fib", "Let F(1) = F(2) = 1 and F(n) = F(n-1) + F(n-2). What is the remainder when F(99) is divided by 97?", f[99] % 97)
sq = {i * i for i in range(1, 1001) if i * i <= 10 ** 6} | {i ** 3 for i in range(1, 101) if i ** 3 <= 10 ** 6}
p("sqcube", "How many integers from 1 to 1000000 inclusive are perfect squares or perfect cubes (or both)?", len(sq))
sub = sum(1 for r in range(0, 13) for c in itertools.combinations(range(1, 13), r) if sum(c) % 5 == 0)
p("subsets", "How many subsets of {1, 2, ..., 12}, including the empty set, have a sum that is divisible by 5?", sub)
# trains: integer meeting time in minutes
p("trains", "Two trains start at the same time from towns 330 km apart and travel toward each other on the same track. One goes 80 km/h and the other 70 km/h. A bird starts at the faster train and flies back and forth between the trains at 120 km/h until they meet. How many kilometers does the bird fly in total?", 330 * 120 // 150)
ages = next((s, d) for d in range(1, 100) for s in range(1, 100) if d == 4 * s and d + 20 == 2 * (s + 20))
p("ages", "A mother is four times as old as her son. In 20 years she will be twice as old as he will be then. How old is the mother now?", ages[1])
w = sum(1 for a in range(1, 7) for b in range(1, 7) for c in range(1, 7) if a + b + c == 10)
p("dice", "Three fair six-sided dice are rolled. Out of the 216 equally likely outcomes (ordered), how many give a total of exactly 10?", w)

with open(sys.argv[1], "w") as fo:
    for r in R: fo.write(json.dumps(r, separators=(",", ":")) + "\n")
print(len(R), [r["a"] for r in R])
