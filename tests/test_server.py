import time
import requests

HOST = "http://localhost:8000"
TEST_TOKEN = "test_token"


def test_multiple_concurrent_validations():
    """Test handling multiple concurrent validation requests"""
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}

    response = requests.get(f"{HOST}/", headers=headers)
    assert response.status_code == 200

    # Start first validation
    response1 = requests.post(
        f"{HOST}/validate/step_0/out_e7d1e196-b360-40fb-9308-36c82bf1e2f3.jsonl",
        json={
            "file_sha": "835913f1afb779f4dc05d95e2fa4c13474cf64450c88878e9bc00d444e0dc71b"
        },
        headers=headers,
    )
    print(response1.json())
    assert response1.status_code == 200

    response2 = requests.post(
        f"{HOST}/validate/step_0/out_18801962-5b97-421c-899e-b3b586498528.jsonl",
        json={
            "file_sha": "dda4cc941136943f13560e421b23cd0a527b6a11a969ac083988c82a10e12b71"
        },
        headers=headers,
    )
    assert response2.status_code == 200

    # Start second validation immediately
    response3 = requests.post(
        f"{HOST}/validate/step_0/out_f1871375-25f4-4ef3-bc4a-52fb8e1320da.jsonl",
        json={
            "file_sha": "76af4399e2c34864f362e9ec13336dd27e48586d27bf258495c1760be0cf6531"
        },
        headers=headers,
    )
    assert response3.status_code == 200

    # Check both statuses
    while True:
        status1 = requests.get(
            f"{HOST}/status/step_0/out_e7d1e196-b360-40fb-9308-36c82bf1e2f3.jsonl",
            headers=headers,
        )
        status2 = requests.get(
            f"{HOST}/status/step_0/out_18801962-5b97-421c-899e-b3b586498528.jsonl",
            headers=headers,
        )
        status3 = requests.get(
            f"{HOST}/status/step_0/out_f1871375-25f4-4ef3-bc4a-52fb8e1320da.jsonl",
            headers=headers,
        )

        assert status1.status_code == 200
        assert status2.status_code == 200
        assert status3.status_code == 200
        statuses = [i.json()["status"] for i in [status1, status2, status3]]
        if all(status != "pending" for status in statuses):
            break
        time.sleep(0.2)

    print(status1.json()["status"], status2.json()["status"], status3.json()["status"])
    assert status1.json()["status"] == "accept"
    assert status2.json()["status"] == "reject"
    assert status3.json()["status"] == "accept"

    # Invalidate the file
    response = requests.post(
        f"{HOST}/invalidate/step_0/out_e7d1e196-b360-40fb-9308-36c82bf1e2f3.jsonl",
        headers=headers,
    )
    assert response.status_code == 200
    print(response.json()["message"])
    assert response.json()["message"].startswith("Invalidated")

    response = requests.post(
        f"{HOST}/invalidate/step_0/out_e7d1e196-b360-40fb-9308-36c82bf1e2f3.jsonl",
        headers=headers,
    )
    assert response.status_code == 200
    print(response.json()["message"])
    assert not response.json()["message"].startswith("Invalidated")

    response = requests.post(
        f"{HOST}/invalidate/step_0/out_18801962-5b97-421c-899e-b3b586498528.jsonl",
        headers=headers,
    )
    assert response.status_code == 200
    print(response.json()["message"])
    assert not response.json()["message"].startswith("Invalidated")

    response = requests.post(
        f"{HOST}/invalidate/step_0/out_f1871375-25f4-4ef3-bc4a-52fb8e1320da.jsonl",
        headers=headers,
    )
    assert response.status_code == 200
    assert response.json()["message"].startswith("Invalidated")

    response = requests.post(
        f"{HOST}/invalidate/step_0/out_f1871375-25f4-4ef3-bc4a-52fb8e1320da.jsonl",
        headers=headers,
    )
    assert response.status_code == 200
    assert not response.json()["message"].startswith("Invalidated")


# TODO: Test with address


def test_missing_file_sha():
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    response = requests.post(
        f"{HOST}/validate/step_0/out_39c1b4da-ad27-4eee-8960-97d3f722e67c.jsonl",
        json={},
        headers=headers,
    )
    assert response.status_code == 422


def test_not_found():
    headers = {"Authorization": f"Bearer {TEST_TOKEN}"}
    response = requests.get(f"{HOST}/status/step_0/out_kwafhkwhfkw", headers=headers)
    assert response.status_code == 404
