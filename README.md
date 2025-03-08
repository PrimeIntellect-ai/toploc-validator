# Leviticus

A file validation server with a REST API interface.

## Installation

### Local Development

```bash
uv venv .venv
source .venv/bin/activate  # On Unix
uv pip install -e .
```

### Docker

```bash
docker build -t leviticus .
docker run -p 8000:8000 leviticus
```

## Quick Start

Pull and run the Docker image:
```bash
# Pull the latest image
docker pull jackmin801/leviticus:latest

# Run the server with 2 second validation time on port 8000 (default)
docker run -p 8000:8000 -d jackmin801/leviticus:latest --debug-validation-time 2.0 --port 8000
```

Example API usage:
```bash
# Start validation for a file
curl -X POST http://localhost:8000/validate/myfile.txt \
  -H "Content-Type: application/json" \
  -d '{"file_sha": "abc123"}'

# Validate too quickly will return a 429
curl -X POST http://localhost:8000/validate/myfile1.txt \
    -H "Content-Type: application/json" \
    -d '{"file_sha": "abc1234"}'

# Check validation status
curl http://localhost:8000/status/myfile.txt

# Sleep for 2 seconds and check status again
sleep 2
curl http://localhost:8000/status/myfile.txt
```

## Usage

### Running the Server

#### Local Development

```bash
leviticus [--debug-validation-time SECONDS] [--port PORT]
```

Options:
- `--debug-validation-time`: Set validation simulation time (default: 5.0 seconds)
- `--port`: Set server port (default: 8000)

#### Docker

```bash
docker run -p 8000:8000 leviticus --debug-validation-time 2.0
```

### API Endpoints

#### Start Validation

```http
POST /validate/{filepath}
Content-Type: application/json

{
    "file_sha": "sha256_hash_of_file"
}
```

Response (Success):
```json
{
    "message": "Validation started for {filepath}"
}
```

Response (Server Busy - 429):
```json
{
    "detail": "Server is busy processing {current_filepath}. Please retry later."
}
```

Note: The server processes one validation at a time. If a validation request is made while another validation is in progress, the server will respond with a 429 (Too Many Requests) status code.

#### Check Validation Status

```http
GET /status/{filepath}
```

Response:
```json
{
    "status": "pending|accept|reject",
    "is_current": true|false
}
```

#### Health Check

```http
GET /
```

Response:
```json
{
    "message": "File Validation Server"
}
```
