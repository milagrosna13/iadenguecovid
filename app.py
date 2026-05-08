from flask import Flask, render_template, request

app = Flask(__name__)

@app.route("/")
def inicio():
    return render_template("index.html", resultado=None)

@app.route("/analizar", methods=["POST"])
def analizar():
    # 1. PERCEPCIÓN (Sensores)
    fiebre = "fiebre" in request.form
    tos = "tos" in request.form
    dolor_garganta = "dolor_garganta" in request.form
    dolor_muscular = "dolor_muscular" in request.form
    viaje_reciente = "viaje_reciente" in request.form
    contacto_dengue = "contacto_dengue" in request.form
    asma = "asma" in request.form
    hipertension = "hipertension" in request.form
    residencia = request.form.get("residencia", "otra")

    # 2. MOTOR DE INFERENCIA (Asignación de probabilidades)
    prob_covid = 0
    prob_dengue = 0
    alertas = []

    # --- REGLAS BASE ---
    # La fiebre suma a los dos
    if fiebre:
        prob_covid += 20
        prob_dengue += 20
    
    if tos: prob_covid += 30
    if dolor_garganta: prob_covid += 20
    if dolor_muscular: prob_dengue += 30

    # --- REGLAS EPIDEMIOLÓGICAS (Ajuste de probabilidad según el TP) ---
    if viaje_reciente and contacto_dengue:
        prob_dengue += 30
        prob_covid -= 20 # Reducimos la de Covid como pide el caso

    if residencia == "corrientes":
        prob_dengue += 30 # Aumentamos Dengue por brote local

    # --- ACTUADORES (Riesgos) ---
    if asma or hipertension:
        alertas.append("⚠️ ALTO RIESGO: Derivar a sala de atención general. Evitar medicación contraindicada.")

    # 3. TOMA DE DECISIÓN (Comparamos quién tiene más puntos)
    if prob_dengue == 0 and prob_covid == 0:
        resultado = "✅ No sospechoso. Síntomas insuficientes."
    
    elif prob_dengue > prob_covid:
        resultado = f"🦟 SOSPECHOSO DE DENGUE (Probabilidad: Dengue {prob_dengue}% vs Covid {prob_covid}%)"
    
    elif prob_covid > prob_dengue:
        resultado = f"🦠 SOSPECHOSO DE COVID-19 (Probabilidad: Covid {prob_covid}% vs Dengue {prob_dengue}%)"
    
    else:
        # Si empatan en puntos
        resultado = f"🔍 CUADRO DUDOSO (Empate: {prob_dengue}% a {prob_covid}%). Requiere hisopado."

    # Sumamos las alertas médicas si las hay
    if alertas:
        resultado += " | " + " ".join(alertas)

    return render_template("index.html", resultado=resultado)

if __name__ == "__main__":
    app.run(debug=True)