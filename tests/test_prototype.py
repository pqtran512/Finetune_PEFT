import sys
from pathlib import Path

# Add project root to path and force mock mode for testing
_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(_REPO_ROOT))

if "--mock" not in sys.argv:
    sys.argv.append("--mock")

import pytest
from prototype.app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_switch_model(client):
    """Switch between base CodeLlama-7B and the fine-tuned adapter."""
    status = client.get("/api/status").get_json()
    assert status["active_model"] == "finetuned"
    ids = [item["id"] for item in status["models"]]
    assert ids == ["base", "finetuned"]

    try:
        switched = client.post("/api/model", json={"model": "base"})
        assert switched.status_code == 200
        assert switched.get_json()["active_model"] == "base"

        unknown = client.post("/api/model", json={"model": "other"})
        assert unknown.status_code == 400

        response = client.post("/api/generate", json={"prompt": "Viết hàm kiểm tra số nguyên tố", "model": "base"})
        assert response.status_code == 200
        import json
        result = None
        saw_model_info = False
        for chunk in response.data.decode("utf-8").splitlines():
            if not chunk.strip():
                continue
            event = json.loads(chunk)
            if event.get("step") == "model_info":
                saw_model_info = True
            if event.get("step") == "result":
                result = event
        assert saw_model_info
        assert result is not None
        assert result["model"] == "base"
        assert "CodeLlama-7B" in result["generated_code"]
    finally:
        client.post("/api/model", json={"model": "finetuned"})


def test_status(client):
    """Test the status endpoint returns mock mode details successfully."""
    response = client.get('/api/status')
    assert response.status_code == 200
    data = response.get_json()
    assert "status" in data
    assert "device" in data
    assert "Mock" in data["status"] or "Ready" in data["status"]

def test_convert_nested_list_of_int_arrays():
    """[[1,3],[2,6]] + List<int[]> must become List.of(new int[]{...}, ...)."""
    from prototype.app import smart_preprocess_input, _convert_single_arg

    params = [{"type": "List<int[]>", "name": "intervals"}]
    got = smart_preprocess_input("[[1,3], [2,6], [8,10], [9,12]]", params)
    assert got == (
        "(new ArrayList<>(List.of("
        "new int[]{1,3}, new int[]{2,6}, new int[]{8,10}, new int[]{9,12})))"
    )

    assert _convert_single_arg("[[1, 3], [2, 6]]", "int[][]") == (
        "new int[][]{new int[]{1, 3}, new int[]{2, 6}}"
    )
    assert _convert_single_arg("[1, 2, 3]", "List<Integer>") == (
        "new ArrayList<>(List.of(1, 2, 3))"
    )
    assert _convert_single_arg("[1, 2, 3]", "int[]") == "new int[]{1, 2, 3}"


def test_suggest_input(client):
    """Test the smart input suggestion parser endpoint."""
    code = """
    import java.util.List;
    public class Problem {
        public static List<Integer> rollingMax(List<Integer> numbers) {
            return null;
        }
    }
    """
    response = client.post('/api/suggest-input', json={"code": code})
    assert response.status_code == 200
    data = response.get_json()
    assert data["method_name"] == "rollingMax"
    assert data["return_type"] == "List<Integer>"
    assert len(data["params"]) == 1
    assert data["params"][0]["name"] == "numbers"
    assert data["params"][0]["type"] == "List<Integer>"

def test_run_code(client):
    """Test compiling and executing Java code via the runner endpoint."""
    code = """
    import java.util.*;
    public class Problem {
        public static List<Integer> rollingMax(List<Integer> numbers) {
            List<Integer> result = new ArrayList<>();
            if (numbers.isEmpty()) return result;
            int max = numbers.get(0);
            for (int n : numbers) {
                max = Math.max(max, n);
                result.add(max);
            }
            return result;
        }
    }
    """
    # Test execution with formatted arguments
    response = client.post('/api/run', json={"code": code, "input_args": "[1, 2, 4, 3, 5]"})
    assert response.status_code == 200
    data = response.get_json()
    
    # If Java environment is installed on the testing environment, this should succeed.
    # Otherwise, it might return compile/runtime stage failure, which is also a valid API response.
    if data.get("success"):
        assert "[1, 2, 4, 4, 5]" in data["output"]
    else:
        # If it failed to run (e.g. no Java SDK installed), it should still be a valid JSON with error stages
        assert "stage" in data
        assert data["success"] is False

def test_enhance_preview(client):
    """Test the enhance-preview endpoint returns enhanced Java prefix."""
    response = client.post('/api/enhance-preview', json={"prompt": "Kiểm tra số nguyên tố"})
    assert response.status_code == 200
    data = response.get_json()
    assert data["input_type"] == "NL"
    assert "public class Problem {" in data["prefix"]
    assert "Kiểm tra số nguyên tố" in data["prefix"]
    assert data["prefix"].endswith("    public static ")

def test_generate_natural_language(client):
    """Test /api/generate with natural language input in mock mode."""
    response = client.post('/api/generate', json={"prompt": "Viết hàm kiểm tra số nguyên tố"})
    assert response.status_code == 200
    
    # Đọc dữ liệu stream từ NDJSON
    chunks = response.data.decode('utf-8').splitlines()
    assert len(chunks) > 0
    
    import json
    events = []
    result_data = None
    for chunk in chunks:
        if not chunk.strip():
            continue
        data = json.loads(chunk)
        events.append(data)
        if data.get("step") == "result":
            result_data = data
            
    # Xác minh các bước log thực tế đã được gửi
    steps = [ev.get("step") for ev in events]
    assert "init" in steps
    assert "enhance_start" in steps
    assert "model_start" in steps
    assert "compile_start" in steps
    assert "build_finished" in steps
    assert "quality_start" in steps
    assert steps.index("result") < steps.index("quality_start")

    updates = [ev for ev in events if ev.get("step") == "quality_update"]
    assert updates
    assert steps.index("quality_start") < steps.index("quality_update")
    
    # Code is returned before the quality tools finish.
    assert result_data is not None
    assert "generated_code" in result_data
    assert "full_code" in result_data
    assert "public class Problem {" in result_data["full_code"]
    assert "isPrime" in result_data["full_code"]
    assert result_data["input_type"] == "NL"
    assert result_data["quality"]["status"] == "CHECKING"
    assert result_data["quality"]["pending"]
    quality = updates[-1]["quality"]
    assert quality["pending"] == []
    assert quality["status"] in {
        "TOOLS_MISSING", "PASSED", "COMPILE_ERROR", "FAILED", "TIMEOUT", "ERROR",
    }
    assert "tools" in quality
