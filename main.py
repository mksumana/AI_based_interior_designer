from flask import Flask, render_template, request
import requests
import base64

app = Flask(__name__)
API_TOKEN = "xxx"
MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"

headers = {
    "Authorization": f"Bearer {API_TOKEN}"
}

def query(payload):
    response = requests.post(
        f"https://api-inference.huggingface.co/models/{MODEL_ID}",
        headers=headers,
        json=payload,
    )
    try:
        response_json = response.json()
        if "error" in response_json:
            print("Hugging Face Error:", response_json["error"])
            return None
    except:
        return response.content


@app.route("/", methods=["GET", "POST"])
def index():
    image_data = None
    prompt = ""
    if request.method == "POST":
        prompt = request.form["prompt"]
        print("prompt: ", prompt)
        image_bytes = query({"inputs": prompt})
        image_data = base64.b64encode(image_bytes).decode("utf-8")
        print("image data: ", image_data)
    return render_template("index.html", image_data=image_data, prompt=prompt)

if __name__ == "__main__":
    app.run(debug=True)
