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
POST /validate/{filename}
Content-Type: application/json

{
    "file_sha": "sha256_hash_of_file"
}
```

Response:
```json
{
    "message": "Validation started for {filename}"
}
```

#### Check Validation Status

```http
GET /status/{filename}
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
