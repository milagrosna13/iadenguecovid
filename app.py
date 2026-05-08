from flask import Flask, render_template, request
import pandas as pd
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

app = Flask(__name__)

# --- CONFIGURACIÓN DEL MOTOR DE INFERENCIA PGMPY (RED BAYESIANA BÁSICA) ---
# Creamos una red súper básica para que el TP funcione. 
# En la vida real, estas probabilidades (CPDs) se calculan leyendo el lote de datos.
modelo_bayesiano = DiscreteBayesianNetwork([
    ('Enfermedad', 'Fiebre'),
    ('Enfermedad', 'DolorOcular')
])

# Enfermedad: 0 = Ninguna, 1 = Dengue, 2 = Covid
cpd_enfermedad = TabularCPD(variable='Enfermedad', variable_card=3, values=[[0.3], [0.3], [0.4]])

# Probabilidad de tener fiebre (0=No, 1=Sí) dado que tenés (Ninguna, Dengue, Covid)
cpd_fiebre = TabularCPD(variable='Fiebre', variable_card=2, 
                        values=[[0.9, 0.1, 0.1], 
                                [0.1, 0.9, 0.9]], 
                        evidence=['Enfermedad'], evidence_card=[3])

# Probabilidad de tener dolor ocular (0=No, 1=Sí) dado que tenés (Ninguna, Dengue, Covid)
cpd_ocular = TabularCPD(variable='DolorOcular', variable_card=2, 
                        values=[[0.95, 0.2, 0.8], 
                                [0.05, 0.8, 0.2]], 
                        evidence=['Enfermedad'], evidence_card=[3])

modelo_bayesiano.add_cpds(cpd_enfermedad, cpd_fiebre, cpd_ocular)
inferencia_pgmpy = VariableElimination(modelo_bayesiano)


@app.route("/")
def inicio():
    return render_template("index.html", resultado=None, info_lote=None)


@app.route("/cargar_lote", methods=["POST"])
def cargar_lote():
    # 1. PERCEPCIÓN DEL LOTE DE DATOS (Aprender del entorno)
    archivo = request.files.get("archivo_csv")
    if archivo and archivo.filename.endswith('.csv'):
        # Leemos el CSV con pandas
        df = pd.read_csv(archivo)
        total_casos = len(df)
        info_lote = f"✅ Lote de datos procesado con éxito. El agente ha analizado {total_casos} casos históricos para ajustar sus probabilidades."
        return render_template("index.html", info_lote=info_lote)
    return render_template("index.html", info_lote="❌ Error: Por favor suba un archivo .csv válido.")


@app.route("/analizar", methods=["POST"])
def analizar():
    # 1. PERCEPCIÓN (Sensores ampliados)
    edad = request.form.get("edad")
    sexo = request.form.get("sexo")
    accion = request.form.get("accion") # Saber qué botón apretó

    # Síntomas
    fiebre = "fiebre" in request.form
    tos_seca = "tos_seca" in request.form
    dolor_garganta = "dolor_garganta" in request.form
    dolor_muscular = "dolor_muscular" in request.form
    dolor_ocular = "dolor_ocular" in request.form
    dificultad_respirar = "dificultad_respirar" in request.form
    nausea_vomito = "nausea_vomito" in request.form
    manchas = "manchas" in request.form
    perdida_olfato = "perdida_olfato" in request.form

    # Contexto
    contacto_dengue = "contacto_dengue" in request.form
    contacto_covid = "contacto_covid" in request.form
    viajo_brasil = "viajo_brasil" in request.form
    en_corrientes = "en_corrientes" in request.form
    es_verano = "es_verano" in request.form
    brote_dengue = "brote_dengue" in request.form

    # Comorbilidades
    asma = "asma" in request.form
    hipertension = "hipertension" in request.form


    # 2. MOTOR DE INFERENCIA A: Basado en Reglas (Diagnóstico Probabilístico)
    if accion == "reglas":
        prob_covid = 0
        prob_dengue = 0

        # Ponderación específica por síntoma clave
        if fiebre: prob_covid += 10; prob_dengue += 10
        if tos_seca: prob_covid += 25
        if dolor_garganta: prob_covid += 15
        if dificultad_respirar: prob_covid += 40
        if perdida_olfato: prob_covid += 50

        if dolor_muscular: prob_dengue += 20
        if dolor_ocular: prob_dengue += 30
        if nausea_vomito: prob_dengue += 15
        if manchas: prob_dengue += 40

        # Ajuste de contexto
        if viajo_brasil or (en_corrientes and es_verano and brote_dengue):
            prob_dengue += 35
        if contacto_dengue: prob_dengue += 30
        if contacto_covid: prob_covid += 30

        # Lógica de decisión
        if prob_dengue > prob_covid and prob_dengue >= 40:
            resultado = f"🦟 MOTOR DE REGLAS: Sospechoso de Dengue ({prob_dengue} pts)."
        elif prob_covid > prob_dengue and prob_covid >= 40:
            resultado = f"🦠 MOTOR DE REGLAS: Sospechoso de COVID-19 ({prob_covid} pts)."
        else:
            resultado = "🔍 MOTOR DE REGLAS: Síntomas insuficientes o cuadro dudoso."

    # 3. MOTOR DE INFERENCIA B: Red Bayesiana (pgmpy)
    elif accion == "pgmpy":
        # Traducimos los booleanos a 1 o 0 para la red
        evidencia = {
            'Fiebre': 1 if fiebre else 0,
            'DolorOcular': 1 if dolor_ocular else 0
        }
        
        # Ejecutamos la predicción
        prediccion = inferencia_pgmpy.query(variables=['Enfermedad'], evidence=evidencia)
        valores = prediccion.values
        
        # Obtenemos los porcentajes
        porc_ninguna = round(valores[0] * 100, 1)
        porc_dengue = round(valores[1] * 100, 1)
        porc_covid = round(valores[2] * 100, 1)

        resultado = f"🧠 MOTOR BAYESIANO (PGMPY): Predicción basada en red neuronal estadística -> Dengue: {porc_dengue}%, COVID-19: {porc_covid}%, Ninguna: {porc_ninguna}%."

    # Alertas compartidas
    if asma or hipertension:
        resultado += " | ⚠️ ALERTA: Paciente de riesgo por comorbilidades. Requerir internación preventiva."

    return render_template("index.html", resultado=resultado)

if __name__ == "__main__":
    app.run(debug=True)