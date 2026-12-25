import unittest
from .v3_gold.behavioral_difficulty import classify_rollout


def response(content,finish='stop'):
    return {'choices':[{'finish_reason':finish,'message':{'content':content}}]}


class TerminalAnswerTests(unittest.TestCase):
    def test_explicit_terminal_forms(self):
        for text in ('Final answer: 2/7','Probability = 2/7',
                     'So, the probability that X happens is 2/7.',
                     'The probability is:\n\n2/7',
                     'Reasoning\nFinal answer: $2/7$'):
            self.assertEqual(classify_rollout(response(text),'RATIONAL','2/7')['outcome'],'CORRECT',text)

    def test_wrong_and_approximate_are_not_repaired(self):
        for text in ('P(X = 5) = 0.5194','The probability is:\n\n(1+2)/9 ≈ 0.3333'):
            self.assertEqual(classify_rollout(response(text),'RATIONAL','2/7')['outcome'],'INCORRECT')

    def test_no_guessing_from_reasoning(self):
        for text in ('We counted 7 cases.','Final answer: 1/2 or 2/7',
                     '<think>Final answer: 2/7','Final answer: 2/7\nBut I am unsure.',
                     r'Broken \boxed{2/7'+'\nFinal answer: 2/7'):
            self.assertEqual(classify_rollout(response(text),'RATIONAL','2/7')['outcome'],'PROTOCOL_FAILED')
        self.assertEqual(classify_rollout(response('Final answer: 2/7','length'),'RATIONAL','2/7')['outcome'],'TRUNCATED')


if __name__=='__main__':unittest.main()
