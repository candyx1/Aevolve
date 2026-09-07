"""Versioned, deterministic 12-probe split; no target-dependent selection."""
import argparse
import json
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path
from .contracts import stable_hash
from .equivalence import parse_exact_rational
from .probe_reference import checked_brick_reference
from .r62_anchored import atomic_json

PROBE_IDS = [72, 360, 300, 358, 361, 303, 306, 19, 397, 47, 252, 146]
TEST_IDS = [3, 51, 96, 344]
DEFERRED_IDS = [221, 251, 156, 192]  # Same symbolic zigzag family, unsupported numeric judge.


def build(dataset):
    rows = [json.loads(s) for s in dataset.read_text(encoding='utf-8').splitlines() if s.strip()]
    if stable_hash(rows) != '2924d13e6aae4a0b0f9fabb7dcd21b9bf7dce37d6fec27d117694c24136e3cba':
        raise ValueError('Dataset changed: reference derivations are tied to the frozen SyntheticMath400 snapshot')
    refs = {}
    def add(i, value, solution, checker):
        if Fraction(value) != parse_exact_rational(rows[i]['answer'], 'RATIONAL'):
            raise ValueError(f'Exact checker disagrees with dataset answer: {i}')
        refs[i] = {'input': rows[i]['input'], 'output': solution + '\n\\boxed{' + str(value) + '}',
                   'sample_id': str(i), 'gold_answer': str(value), 'checker': checker,
                   'label_origin': 'AUTHORED_REFERENCE_WITH_EXACT_ANSWER_CHECK',
                   'source_id': rows[i]['id'], 'problem_hash': stable_hash(rows[i]['input'])}
    solution, provenance = checked_brick_reference(rows[72]['input'], rows[72]['answer'])
    add(72, 6, solution, provenance['checker'])
    n = sum(sum(x != 0 for x in seq) >= 2 and sum(x != 1 for x in seq) >= 2
            for seq in product(range(3), repeat=3))
    add(360, Fraction(n,27), 'Represent each day by its omitted team. There are 3^3=27 equally likely schedules. A and B must each be omitted at most once. If their omission counts are (0,0),(1,0),(0,1),(1,1), there are respectively 1,3,3,6 schedules. Thus the probability is 13/27.', 'OMITTED_TEAM_ENUMERATION')
    n = comb(9,3)*2**6 + comb(9,6)*2**3 - comb(9,3)
    add(300, Fraction(n,3**9), 'Treat the nine choices as labeled positions. Exactly three oranges gives C(9,3)2^6 outcomes; exactly six apples gives C(9,6)2^3. Their intersection has three oranges and six apples, giving C(9,3) outcomes. Inclusion-exclusion gives 5964 favorable outcomes out of 3^9, or 1988/6561.', 'INCLUSION_EXCLUSION_COUNT')
    n = sum(sum(a*b for a,b in zip(bits,[1]*10+[5,5,10,25]))>=15 for bits in product((0,1),repeat=14))
    add(358, Fraction(n,2**14), 'Count the complement, total heads value below 15 cents. The quarter must be tails. If the dime is heads, both nickels must be tails and at most four pennies are heads: sum C(10,k), k=0..4, is 386. If the dime is tails, zero heads nickels allows all 1024 penny patterns, one heads nickel allows 2*(1024-1)=2046, and two heads nickels allows 386. The complement has 3842 outcomes. Hence the probability is (16384-3842)/16384=6271/8192.', 'COIN_SUBSET_ENUMERATION')
    value = sum(Fraction(comb(4,k)*3**k*9**(4-k),12**4) for k in (3,4))
    add(361, value, 'Each die shows a two-digit number with probability 3/12=1/4. More two-digit than one-digit outcomes means three or four successes. The binomial probability is C(4,3)(1/4)^3(3/4)+(1/4)^4=13/256.', 'BINOMIAL_EXACT')
    n=sum(10<=a*b<=99 for a in (2,3,4,5) for b in (1,3,5,7,9))
    add(303, Fraction(n,20), 'The 20 ordered spinner pairs are equally likely. For first values 2,3,4,5, the numbers of qualifying second values are respectively 3,3,4,4. Every product is below 100. Thus the probability is 14/20=7/10.', 'SPINNER_ENUMERATION')
    n=sum(len({0 if x<4 else 1 if x<9 else 2 for x in s})==2 for s in combinations(range(12),5))
    add(306, Fraction(n,comb(12,5)), 'Partition purchases by the absent category. Using only rap and country but both gives C(9,5)-C(4,5)-C(5,5)=125. Rap and metal gives C(7,5)=21. Country and metal gives C(8,5)-C(5,5)=55. These cases are disjoint, giving 201/C(12,5)=67/264.', 'CD_SUBSET_ENUMERATION')
    n=sum(sum(a+b==7 for a,b in combinations(x,2))==1 for x in product(range(1,7),repeat=5))
    add(19, Fraction(n,6**5), 'Choose the unique complementary pair of positions in C(5,2)=10 ways. Choose its unordered face pair from {1,6},{2,5},{3,4} in 3 ways and its orientation in 2 ways. The remaining positions cannot use either face of that pair. From the other four faces there are 4^3=64 assignments; those containing both faces of either remaining complementary pair number 2*(64-2*27+8)=36. Both complementary pairs cannot occur in only three positions. Thus 28 assignments remain. The probability is 10*3*2*28/6^5=35/162.', 'FIVE_DICE_ENUMERATION')
    n=sum('111' not in ''.join(map(str,b)) for b in product((0,1),repeat=10))
    f=Fraction(n,1024)
    add(397, f.numerator+f.denominator, 'Let a_n count binary strings avoiding 111. Classify by endings 0,01,011 to obtain a_n=a_(n-1)+a_(n-2)+a_(n-3), with a_0=1,a_1=2,a_2=4. The successive values through n=10 are 7,13,24,44,81,149,274,504. Thus the probability is 504/1024=63/128, and the requested sum is 191.', 'BINARY_STRING_ENUMERATION')
    n=sum(len(set(s)&{0,1,2,3})>=2 for s in combinations(range(10),4))
    add(47, n+1, 'Fix the four chosen numbers. Exactly two, three, or four matches yield C(4,2)C(6,2)=90, C(4,3)C(6,1)=24, and 1 lottery selections. Conditional on a prize, the 115 selections are equally likely; only one is the grand prize. The conditional probability is 1/115, giving numerator plus denominator 116.', 'LOTTERY_ENUMERATION')
    dist={1:Fraction(1)}
    for total in range(2,100):
        nxt={}
        for hit,p in dist.items():
            nxt[hit]=nxt.get(hit,0)+p*Fraction(total-hit,total)
            nxt[hit+1]=nxt.get(hit+1,0)+p*Fraction(hit,total)
        dist=nxt
    add(252, dist[50], 'After n shots, the hit count is uniform on 1,...,n-1. This holds at n=2. For an interior count i at n+1, the probability is [(i-1)/n+(n-i)/n]/(n-1)=1/n. The endpoint counts also each have probability 1/n. Induction gives a uniform count on 1,...,99 after 100 shots, so exactly 50 hits has probability 1/99.', 'EXACT_URN_RECURRENCE')
    values=[2**a+2**b for a in range(37) for b in range(a) if 2**a+2**b<=10**11]
    f=Fraction(sum(x%9==0 for x in values),len(values))
    add(146, f.numerator+f.denominator, 'Write each number uniquely as 2^a+2^b with 0<=b<a. For a<=35 all C(36,2)=630 pairs qualify. For a=36, b=0,...,34 qualify and b=35 does not; larger a are impossible. Thus there are 665 numbers. Since 2 has order 6 modulo 9 and 2^3=-1 modulo 9, divisibility is equivalent to a-b=3 mod 6. Among exponents 0,...,35, complementary residue classes give 3*6*6=108 pairs. Exponent 36 contributes six more, b=3,9,...,33. The probability is 114/665=6/35; the requested sum is 41.', 'BINARY_POWER_ENUMERATION')
    test=[{'slot_id':f'test:{i}', 'sample_id':rows[i]['id'], 'problem':rows[i]['input'],
           'gold_answer':str(parse_exact_rational(rows[i]['answer'],'RATIONAL')), 'answer_type':'RATIONAL',
           'dataset_index':str(i)} for i in TEST_IDS]
    result={'version':'R62_PROBE12_TEST4_V1','dataset_hash':stable_hash(rows),
            'probe':[refs[i] for i in PROBE_IDS], 'test':test, 'calibration_ids':['25'],
            'deferred_symbolic_ids':list(map(str,DEFERRED_IDS)),
            'selection_policy':'Manual mechanism diversity, selected without target outcomes; old test IDs moved to probe are no longer held out.',
            'test_scope':'Four numeric diagnostic holdouts; not a fresh statistical benchmark. Four symbolic variants remain deferred.'}
    result['split_hash']=stable_hash(result)
    return result


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); result=build(a.dataset);atomic_json(a.output,result)
    print(json.dumps({'probe_count':len(result['probe']),'test_count':len(result['test']),'split_hash':result['split_hash']}))


if __name__=='__main__':main()
