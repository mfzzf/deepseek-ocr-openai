# DeepSeek-OCR

DeepSeek-OCR 是一款先进的光学字符识别（OCR）模型，能够识别图片中的文字并将其转换为指定的文本格式。本项目提供了一个与 OpenAI API 兼容的服务，方便您在本地部署和调用。

## 主要功能

- **高质量 OCR识别**: 准确识别图片中的印刷体和手写体文字。
- **OpenAI 兼容 API**: 无缝集成到现有使用 OpenAI API 的工作流中。
- **流式响应**: 支持流式输出，可实时获取识别结果。
- **多种部署方式**: 支持本地直接运行和 Docker 容器化部署。
- **多模态输入**: 支持通过 URL 或 Base64 编码的图片输入。

## 环境准备

1.  **克隆仓库:**
    ```bash
    git clone https://github.com/mfzzf/deepseek-ocr-openai.git
    cd DeepSeek-OCR
    ```
    请将 `https://github.com/mfzzf/deepseek-ocr-openai.git` 替换为实际的仓库地址。

2.  **安装依赖:**
    建议使用 Python 3.10 或更高版本。
    ```bash
    pip install -r requirements.txt
    ```
3. **下载模型**
    你需要将模型下载到 `DeepSeek-OCR-vllm/models` 目录下。

## 启动服务

### 本地启动

您可以通过运行 `start_server.sh` 脚本来启动 API 服务：

```bash
cd DeepSeek-OCR-vllm
./start_server.sh
```

服务将默认在 `http://localhost:8000` 启动。

### Docker 启动

您也可以使用 Docker 来构建和运行服务：

1.  **构建 Docker 镜像:**
    ```bash
    docker build -t deepseek-ocr .
    ```

2.  **运行 Docker 容器:**
    ```bash
    docker run -p 8000:8000 --gpus all deepseek-ocr
    ```
    服务将在 `http://localhost:8000` 上可用。

## API 调用示例 (OpenAI 兼容)

服务启动后，您可以像调用 OpenAI 的 `chat.completions` 接口一样调用 DeepSeek-OCR 模型。

> **注意:**
> - 本地部署的服务**不需要** API Key，您可以在请求中忽略 `Authorization` header 或使用任意字符串。
> - `max_tokens` 参数最大支持 **8192**。
> - 模型输入仅支持 base64 编码的图片（即 "data:image/..." 格式），不支持直接通过 `image_url` 传入远程图片地址。

### 非流式请求

#### **cURL**
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ocr",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "convert to markdown"
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "data:image/jpeg;base64,'$(curl -s https://umodelverse-inference.cn-wlcb.ufileos.com/ucloud-maxcot.jpg | base64 | tr -d '\n')'"
            }
          }
        ]
      }
    ]
  }'
```

#### **Python**
```python
import base64
import os
from openai import OpenAI

# Function to encode the image
def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')

# Path to your image
# 请替换为您的图片路径
image_path = os.path.expanduser("~/ucloud.png") 

# Getting the base64 string
base64_image = encode_image(image_path)

client = OpenAI(
    api_key="EMPTY", # 本地服务不需要 key
    base_url="http://localhost:8000/v1/",
)

response = client.chat.completions.create(
  model="deepseek-ocr",
  messages=[
    {
      "role": "user",
      "content": [
        {
          "type": "text",
          "text": "convert to markdown"
        },
        {
          "type": "image_url",
          "image_url": {
            "url": f"data:image/jpeg;base64,{base64_image}"
          }
        }
      ]
    }
  ]
)

print(response.choices[0].message.content)
```

### 流式请求

通过将 `stream` 参数设置为 `true`，您可以实现流式响应。

#### **cURL**
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-ocr",
    "messages": [
      {
        "role": "user",
        "content": [
          {
            "type": "text",
            "text": "convert to markdown"
          },
          {
            "type": "image_url",
            "image_url": {
              "url": "data:image/jpeg;base64,'$(curl -s https://umodelverse-inference.cn-wlcb.ufileos.com/ucloud-maxcot.jpg | base64 | tr -d '\n')'"
            }
          }
        ]
      }
    ],
    "stream": true
  }'
```

#### **Python**
```python
import base64
import os
from openai import OpenAI

# Function to encode the image
def encode_image(image_path):
  with open(image_path, "rb") as image_file:
    return base64.b64encode(image_file.read()).decode('utf-8')

# Path to your image
# 请替换为您的图片路径
image_path = os.path.expanduser("~/ucloud.png") 

# Getting the base64 string
base64_image = encode_image(image_path)

client = OpenAI(
    api_key="EMPTY", # 本地服务不需要 key
    base_url="http://localhost:8000/v1/",
)

stream = client.chat.completions.create(
    model="deepseek-ocr",
    messages=[
        {
          "role": "user",
          "content": [
            {
              "type": "text",
              "text": "convert to markdown"
            },
            {
              "type": "image_url",
              "image_url": {
                "url": f"data:image/jpeg;base64,{base64_image}"
              }
            }
          ]
        }
    ],
    stream=True,
)

for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="")
```
