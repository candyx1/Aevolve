import signal


def equivalent(prediction, gold):
    # Reuse the same Math-Verify parse/verify engine as positive_control/limo_eval.
    from math_verify import parse, verify
    from math_verify.parser import ExprExtractionConfig, LatexExtractionConfig

    configs = [LatexExtractionConfig(), ExprExtractionConfig()]
    old = signal.getsignal(signal.SIGALRM)

    def expired(*_):
        raise TimeoutError("Math equivalence timeout")

    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 2)
    try:
        a = parse("$" + str(gold) + "$", extraction_config=configs)
        b = parse("$" + str(prediction) + "$", extraction_config=configs)
        return bool(a and b and verify(a, b))
    except (Exception, TimeoutError):
        return None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
