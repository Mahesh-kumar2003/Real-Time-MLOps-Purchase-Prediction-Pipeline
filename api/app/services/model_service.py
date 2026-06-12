from app.utils.load_model import model


def predict_output(data):

    features = [[
        data.Quantity,
        data.UnitPrice,
        data.purchase_hour,
        data.CountryIndex
    ]]

    prediction = model.predict(features)

    return int(prediction[0])