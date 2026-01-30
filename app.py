from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
with open("MLR_model.pkl", "rb") as file:
    model = pickle.load(file)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        bedrooms = float(request.form["bedrooms"])
        bathrooms = float(request.form["bathrooms"])
        sqft_living = float(request.form["sqft_living"])
        sqft_lot = float(request.form["sqft_lot"])
        floors = float(request.form["floors"])
        waterfront = float(request.form["waterfront"])
        view = float(request.form["view"])
        condition = float(request.form["condition"])
        sqft_above = float(request.form["sqft_above"])
        sqft_basement = float(request.form["sqft_basement"])
        yr_built = float(request.form["yr_built"])
        yr_renovated = float(request.form["yr_renovated"])
        city = float(request.form["city"])      # encoded value
        country = float(request.form["country"])# encoded value

        input_data = np.array([[bedrooms, bathrooms, sqft_living, sqft_lot,
                                floors, waterfront, view, condition,
                                sqft_above, sqft_basement, yr_built,
                                yr_renovated, city, country]])

        result = model.predict(input_data)
        prediction = int(result[0])

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
