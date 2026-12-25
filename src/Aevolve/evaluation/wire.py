from collections import Counter

from Aevolve.core.io import file_hash, read, stable_hash


def audit_evaluation_wire(directory, label, records, questions, benchmark_ids, expected_replicas):
    """Bind every graded observation to its actual HTTP body and token IDs.

    CPU only: reconstruct frozen target messages and sampling, locate the
    identity-bound Client cache, and verify the pinned replica route. No model
    request is sent and no numerical evaluation source is modified.
    """
    from Aevolve.data.messages import TARGET_MESSAGE_PROTOCOL, target_messages

    work = directory / "evaluations/stage" / label
    contract = read(work / "protocol.json")
    deployment = read(work / "effective_deployment.json")
    assert contract["model"]["identity"] == deployment["identity"]
    endpoints = deployment["api_bases"]
    assert len(endpoints) == len(set(endpoints)) == expected_replicas
    by_id = {q["question_id"]: q for q in questions}
    used = set()
    routes = Counter()
    for row in records:
        q = by_id[row["question_id"]]
        assert (
            row["model_identity"] == deployment["identity"] and row["expected_answer"] == q["expected_answer"]
        )
        greedy = row["question_id"] in benchmark_ids
        seed = 20261020 + row["seed_index"] * 1000003
        assert row["seed"] == seed
        body = dict(
            model=deployment["model"],
            messages=target_messages(q["problem"], TARGET_MESSAGE_PROTOCOL),
            temperature=0.0 if greedy else 0.7,
            top_p=1.0 if greedy else 0.95,
            seed=seed,
            max_tokens=16384,
            return_token_ids=True,
        )
        assert row["raw_request_hash"] == stable_hash(body)
        identity = {k: v for k, v in dict(deployment, top_p=body["top_p"]).items() if k != "api_key_env"}
        cache = (
            work
            / "calls"
            / (stable_hash(dict(model=identity, body=body, endpoint="/chat/completions")) + ".json")
        )
        actual = read(cache)
        assert actual["request"] == body
        endpoint = endpoints[int(stable_hash(body["messages"]), 16) % len(endpoints)]
        assert actual["api_base"] == endpoint
        response = actual["response"]
        choice = response["choices"][0]
        tokens = choice["token_ids"]
        normalized = dict(
            response=dict(
                choices=[
                    dict(
                        message=dict(content=choice["message"].get("content") or ""),
                        finish_reason=choice["finish_reason"],
                    )
                ],
                usage=response.get("usage", {}),
            ),
            request_hash=stable_hash(body),
        )
        assert row["raw_response_sha256"] == stable_hash(normalized), (
            "Graded text differs from actual HTTP response"
        )
        assert tokens and all(type(t) is int for t in tokens)
        assert len(tokens) == row["generated_token_count"] == response["usage"]["completion_tokens"]
        assert stable_hash(tokens) == row["generated_token_ids_sha256"]
        assert choice["finish_reason"] == row["finish_reason"]
        used.add(str(cache))
        routes[endpoint] += 1
    assert len(used) == len(records), "Two distinct observations reused one physical request"
    receipt = dict(
        status="PASS_ALL_ACTUAL_HTTP_BODIES_ROUTES_AND_TOKEN_IDS",
        label=label,
        observations=len(records),
        distinct_http_responses=len(used),
        routes=dict(routes),
        expected_questions_and_seeds_checked=True,
        no_additional_inference=True,
        protocol_sha256=file_hash(work / "protocol.json"),
        deployment_sha256=file_hash(work / "effective_deployment.json"),
    )
    return receipt
