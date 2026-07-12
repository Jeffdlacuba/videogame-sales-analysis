# Paso 1. Abre el archivo de datos y estudia la información general 
# Ruta de archivo:
# /datasets/games.csv . Descarga el dataset


import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from scipy import stats as st

df=pd.read_csv('/datasets/games.csv')


# Reemplaza los nombres de las columnas (ponlos en minúsculas).
df.columns=df.columns.str.lower()


# Convierte los datos en los tipos necesarios.

# Para la columna 'year_of_release', lo convertimos a un tipo integer
df['year_of_release']=df['year_of_release'].astype('Int64')
# Para la columna 'critic_score', lo convertimos a un tipo integer. Primero corroborando la información que es posible este cambio
critic_score_w_nan=df[df['critic_score'].notnull()]['critic_score']
np.array_equal(critic_score_w_nan,critic_score_w_nan.astype(int)) # usamos el int para verificar si es posible cambiar de float a int
df['critic_score']=critic_score_w_nan.astype('Int64') # realizamos la conversión incluyendo los valores ausentes
# Verificamos que quiere decir tbd en nuestra columna de 'user_score'.
consulta_tbd="user_score in 'tbd'"
df.query(consulta_tbd).groupby('year_of_release')['genre'].count().reset_index()
df.query(consulta_tbd).groupby('platform')['user_score'].count().sort_values()
# df.query(consulta_tbd).groupby('name')['user_score'].count().sort_values()
df.query(consulta_tbd).agg({'na_sales':'sum','eu_sales':'sum','jp_sales':'sum'})





# Describe las columnas en las que los tipos de datos han sido cambiados y explica por que

    # La columna 'year_of_release' se ha cambiado porque el año tiene que estar en un tipo de variable tipo 'int', ya que no tiene sentido que sea un valor float porque no hay años con decimales.
    # La columna 'critic_score' se ha cambiado a int debido a que las calificaciones no tienen valores decimales. Esto se comprobó con la función np.array_equal. En la columna se presentan números enteros. 
    # La caluma 'user_score' contiene la calificación de las personas y es un número que puede ser usado para algun tipo de operacion matemática.



# Si es necesario, elige la manera de tratar los valores ausentes:

#verificamos que columnas cuentan con valores ausentes.
df.isna().sum() # si cuenta con valores ausentes en 4 columnas.
#columna 'name'
df.query("name.isna()") # Datos innecesarios para nuestro análisis.
df.dropna(subset='name', inplace=True) #eliminamos los valores ausentes en la columna
#columna 'year_of_release'
df.query("year_of_release.isna()")['genre'].value_counts() # Los generos de action y sports son los más frecuentes que no cuentan con año de lanzamiento y los menos frecuentes son den adventure, platform y strategy.
df.query("year_of_release.isna()")['platform'].value_counts() # Las plataformas de PS2 y Wi son las más frencuentes que no tienen año de lanzamiento y las menos frecuentes son de GB y PSV.
ventas_totales=df.agg({'na_sales':'sum','eu_sales':'sum','jp_sales':'sum','other_sales':'sum'})
ventas_año_lanzamiento_ausente=df.query("year_of_release.isna()").agg({'na_sales':'sum','eu_sales':'sum','jp_sales':'sum','other_sales':'sum'})
proporción_ventas=ventas_año_lanzamiento_ausente*100/ventas_totales #vemos que la proporción es muy pequeña por lo que se puede prescindir de estos valores de los años ausentes.
df.dropna(subset='year_of_release', inplace=True)
#columna 'critic_score'
critic_score_vacios=df.query("critic_score.isna()") # Las reseñas de los expertos ausentes son 8461 que representa aprox el 50% de toda la data. Por lo que se tiene que rellenar con algún dato.
df['critic_score'].describe() # Presenta variabilidad en los datos con scores mínimos de 13 y máximos de 98. Tiene como media 71 de score. Se rellenará con datos de la mediana.
df['critic_score'].plot(kind='hist')
plt.show()
critic_score_median=df['critic_score'].median()
df['critic_score']=df['critic_score'].fillna(critic_score_median)
df['critic_score'].fillna(critic_score_median).plot(kind='hist') # este gráfico no representa lo que realmente debería ser, porque lo ideal sería que se emplea un análisis de machine learning para tener mejores referencias de los datos a rellenar.
plt.show()
#columna 'user_score'
user_score_vacios=df.query("user_score.isna()") # Las reseñas de los usuarios ausentes son 8981 que representa aprox el 50% de toda la data. Por lo que se tiene que rellenar con algún dato.
df['user_score'].describe() # Presenta variabilidad en los datos con scores mínimos de 0 y máximos de 9.7. Tiene como media 7.12 de score. Se rellenará con datos de la mediana.
df['user_score'].plot(kind='hist')
plt.show()
user_score_median=df['user_score'].median()
df['user_score']=df['user_score'].fillna(user_score_median)
df['user_score'].fillna(user_score_median).plot(kind='hist') # este gráfico no representa lo que realmente debería ser, porque lo ideal sería que se emplea un análisis de machine learning para tener mejores referencias de los datos a rellenar.
plt.show()
#columna 'rating'
rating_vacios=df.query("rating.isna()") # Las clasificaciones ausentes son 6676 que representa aprox el 40% de toda la data. Por lo que se tiene que rellenar con algún dato.
df['rating']=df['rating'].fillna('') # Se rellenará con un string vacío indicando que no se cuenta con esa información.



# Explica por qué rellenaste los valores ausentes como lo hiciste o por qué decidiste dejarlos en blanco.

    # Primero la columa 'name' existe dos juegos que no tienen nombres, donde su año de lanzamiento fue en 1993 en la plataforma GEN, no cuentan con género. Sin embargo, si cuenta con 
    # ventas en norteamérica, europa, japón y en otros países. Como no tiene nombre y género, no son de ayuda estos datos porque se busca determinar si un juego es rentable o no.
    # Es por ese motivo que se eliminarán esas líneas. La ausencia de datos se debe probablemente a la omisión de colocar los datos en la data por parte de algun operario ya que es en el año 1993.




# ¿Por qué crees que los valores están ausentes? Brinda explicaciones posibles.









# Presta atención a la abreviatura TBD: significa "to be determined" (a determinar). Especifica cómo piensas manejar estos casos.
    # Estos valores son como datos ausentes que las personas aún no le han colocado algún score de los juegos que han comprado.
    # En estos casos, se aprecia que los valores de tbd vienen desde el año 1997 inicialmente, luego desde 1999 hasta 2009 se ha encontrado que ha ido aumentando. Desde ese año en adelante,
    # ha tenido una tendencia a la baja, sin embargo, aún cuenta con valores de alrededor de 30 en los dos últimos años de esta data.
    # Respecto a la plataforma donde provienen con mayor frencuencia es la DS y la Wii, en estas plataformas es donde se ha presenciado más valores de tbd.
    # Además, las cantidades de dinero en na_sales, eu_sales y jp_sales, han sido 305.55 ,105.49 y 6.61 respectivamente. 

    # Lo anterior nos indica el valor tbd se ha presentado con mayor frecuencia en norteamérica, lugar donde se ha vendido más que en otros lugares.
    # También, que desde el 2009 en adelante, las personas han ido colocando score a los productos que han comprado.
    # Estos datos nos indica que no hay un score colocado por el usuario, que tiene mayor presencia en norteamérica. En japón, donde las ventas han sido menores



# Calcula las ventas totales (la suma de las ventas en todas las regiones) para cada juego y coloca estos valores en una columna separada.

df['ventas_totales']=df[['na_sales','eu_sales','jp_sales','other_sales']].sum(axis=1)


# Paso 3. Analiza los datos

# Mira cuántos juegos fueron lanzados en diferentes años. ¿Son significativos los datos de cada período?

df.groupby('year_of_release')['name'].count().plot(kind='bar')
plt.show() # se tuvo un pico máximo de ventas en el año 2008 y 2009.

# Observa cómo varían las ventas de una plataforma a otra. Elige las plataformas con las mayores ventas totales y construye una distribución basada en los datos de cada año. 
# Busca las plataformas que solían ser populares pero que ahora no tienen ventas. ¿Cuánto tardan generalmente las nuevas plataformas en aparecer y las antiguas en desaparecer?

sales_per_platform=df.groupby('platform')['ventas_totales'].sum().sort_values(ascending=False) # ordenamos por plataforma la suma de las ventas totales.

top_platforms=sales_per_platform.head(6) # seleccionamos las 5 primeras filas con mayores ventas
top_platforms_index=top_platforms.index # obtenemos las plataformas con las mayores ventas

df_top_platforms=df[df['platform'].isin(top_platforms_index)] # extraemos dichas ventas mayores del  DataFrame existente.

    # Generamos una distribución de las ventas a lo largo de los años. Se imprimirá un gráfico de lineas para determinar la tendencia de cada juego a lo largo de los años.

for platform in top_platforms_index: 
    sales_anual=df_top_platforms[df_top_platforms['platform']==platform].groupby('year_of_release')['ventas_totales'].sum()
    plt.plot(sales_anual.index, sales_anual.values, label=platform)

plt.xlabel('año de venta')
plt.ylabel('ventas en millones de $')
plt.legend()    
plt.show()


less_platforms=sales_per_platform.tail(7) #Busca las plataformas que solían ser populares pero que ahora no tienen ventas.

    # ¿Cuánto tardan generalmente las nuevas plataformas en aparecer y las antiguas en desaparecer?

life_time_platforms=df.groupby('platform')['year_of_release'].agg(['min','max'])

life_time_platforms['duration_years']=life_time_platforms['max']-life_time_platforms['min']

mean_duration= life_time_platforms['duration_years'].mean() # en promedio aparecen y desaparecen 7 y medio años.


# Determina para qué período debes tomar datos. Para hacerlo mira tus respuestas a las preguntas anteriores. Los datos deberían permitirte construir un modelo para 2017.
 
    # De acuerdo con la gráfica de las ventas totales de juegos en las plataformas por año, considero tomar desde el año 2000, ya que se puede ver el comportamiento o patron que siguen
    # algunas plataformas desde que nacen hasta que desaparecen.
    
# Trabaja solo con los datos que consideras relevantes. Ignora los datos de años anteriores.

    # Los datos relevantes serían los nombres de los juegos, las plataformas, año de lanzamiento y las ventas totales desde el año 2005 y antes del año 2016.

for platform in df['platform'].unique():
    condicion=(df['platform']==platform)&(df['year_of_release']>=2005)&(df['year_of_release']<2016)
    sales_anual=df[condicion].groupby('year_of_release')['ventas_totales'].sum()
    plt.plot(sales_anual.index, sales_anual.values, label=platform)

plt.xlabel('año')
plt.ylabel('ventas en millones de $')
plt.legend()    
plt.show()
    

# ¿Qué plataformas son líderes en ventas? ¿Cuáles crecen y cuáles se reducen? Elige varias plataformas potencialmente rentables.

top_18_platfomrs=sales_per_platform.head(18)
top_18_platfomrs.plot(kind='bar')
plt.show()   

 # las líderes en ventas son 


df[df['year_of_release']>=2016].groupby('platform')['ventas_totales'].sum() # nos damos cuenta que las ventas de este año son menores a las de anteriores meses. 
# Eso es debido a que probablemente las ventas del año 2016 no están completas. En ese sentido podríamos tomar solo hasta el año 2015.

# graficamos las top 18 plataformas con mejores ventas totales desde el año 2005 hasta el año 2015. Omitimos el año 2016 porque no contiene todos los datos para emplearlo en el análsis.

for platform in top_18_platfomrs.index:
    df_condition=df[(df['platform']==platform)&(df['year_of_release']>=2005)&(df['year_of_release']<2016)]
    sales_anual=df_condition.groupby('year_of_release')['ventas_totales'].sum()
    plt.plot(sales_anual.index, sales_anual.values, label=platform)
    
plt.xlabel('año')
plt.ylabel('ventas en millones de $')
plt.legend()
plt.show()

    # De acuerdo con el gráfico, se aprecia que las plataformas que se reducen son las que tienen más años desde su lanzamiento y las que recientemente se han lanzado en el 2013, 
    # como la GC y XOne tienen una tendecia a la alza.

# Crea un diagrama de caja para las ventas globales de todos los juegos, desglosados por plataforma. ¿Son significativas las diferencias en las ventas? 
# ¿Qué sucede con las ventas promedio en varias plataformas? Describe tus hallazgos.


sns.boxplot(x='platform', y='ventas_totales', data=df)
plt.xlabel('Plataforma')
plt.ylabel('Ventas globales')
plt.title('Distribución de Ventas Globales por Plataforma')
plt.xticks(rotation=90) 
plt.show()

    # aca se aprecia muchos outliers que no dejan ver claramente los quartiles de las plataformas. Se generarán boxplot sin los outliers que para identificarlos mejor


sns.boxplot(x='platform', y='ventas_totales', data=df, showfliers=False)
plt.xlabel('Plataforma')
plt.ylabel('Ventas globales')
plt.title('Distribución de Ventas Globales por Plataforma')
plt.xticks(rotation=90) 
plt.show()
    # se aprecia que la mediana de las ventas globales NES y GB son las más altas de todas las plataformas estando entre 1 y 1.5 millones de $. Luego, las demás plataformas están
    # con una mediana menor y similar que oscilan entre 0 y 0.5 millones de $. Además, se aprecia que el IQR es significativo  entre las plataformas NES, GB y GEN donde nos indica que el 
    # 50 % de sus ventas globales tiene un mayor margen de valores. También, se presentan muchos outliers, que son valores muy alejados de la mediana o del 1.5 IQR. En todas las plataformas
    # se muestra ello..
    
# Mira cómo las reseñas de usuarios y profesionales afectan las ventas de una plataforma popular (tu elección). Crea un gráfico de dispersión y calcula la correlación entre las reseñas 
# y las ventas. Saca conclusiones.

sns.boxplot(x='platform', y='critic_score', data=df,showfliers=False)
plt.xlabel('Plataforma')
plt.ylabel('critic_score')
plt.title('Distribución de critic_score por Plataforma')
plt.xticks(rotation=90) 
plt.show()

sns.boxplot(x='platform', y='user_score', data=df,showfliers=False)
plt.xlabel('Plataforma')
plt.ylabel('critic_score')
plt.title('Distribución de critic_score por Plataforma')
plt.xticks(rotation=90) 
plt.show()

    # De acuerdo con los gráficos, se va a elegir el XOne porque no se ha visto alterado por el valor de la mediana que se ha colocado en los valores ausentes.
    # A continuación, se presentan los gráficos de dispersión tanto de los usuarios como de los profesionales.

platform_choosen='XOne'
df_platform=df[df['platform']==platform_choosen]

    # en el caso de los usuarios
sns.scatterplot(x='user_score', y='ventas_totales', data=df_platform)
plt.xlabel('puntuación del usuario')
plt.ylabel('ventas totales')
plt.title(f'Relación entre las reseñas del usuuario y las ventas totales de {platform_choosen}')
plt.tight_layout()
plt.show()

    # en el caso de los profesionales
sns.scatterplot(x='critic_score', y='ventas_totales', data=df_platform)
plt.xlabel('puntuación de los profesionales')
plt.ylabel('ventas totales')
plt.title(f'Relación entre las reseñas del profesional y las ventas totales de {platform_choosen}')
plt.tight_layout()
plt.show()

    # calcular la correlación entre las reseñas de los usuarios y las ventas totales 
    
correlacion_usuarios = df_platform['user_score'].corr(df_platform['ventas_totales'])
print(f"Correlación entre las reseñas de usuarios y las ventas: {correlacion_usuarios}")

    # Se percibe una correlación negativa, es decir que a medida que las reseñas de los usuarios son mayores en la plataforma XOne, las ventas disminuyen. Sin embargo, el valor obtenido en la 
    # correlación es de -0.10593, que quiere decir que es un valor bajo o una correlación débil. Esto queire decir que las reseñas no son un factor determinante en que las ventas 
    # dismuyan o aumenten.

    # calcular la correlación entre las reseñas de los usuarios y las ventas totales 
correlacion_profesionales = df_platform['critic_score'].corr(df_platform['ventas_totales'])
print(f"Correlación entre las reseñas de profesionales y las ventas: {correlacion_profesionales}")

    # Se percibe una correlación positiva, es decir que a medida que las reseñas profesionales son mayores en la plataforma XOne, las ventas aumentan también. Sin embargo, el valor obtenido 
    # en la correlación es de 0.36045, que quiere decir que es un valor medio o moderado. Esto queire decir que las reseñas profesionales altas tiene una relación con un ligero aumento de
    # de las ventas. A pesar de ello, estas reseñas con las ventas no están relacionadas fuertemente.
    
#Teniendo en cuenta tus conclusiones compara las ventas de los mismos juegos en otras plataformas.

name_platform_XOne=df_platform['name'].value_counts().index
df_name_platform=df[df['name'].isin(name_platform_XOne)]
df_name_platform_without_XOne=df_name_platform[df_name_platform['platform']!='XOne']
    # Agrupar por juego todas las plataformas de los juegos que pertenecen a la plataforma XOne
# sales_per_name_and_platform = df_name_platform_without_XOne.groupby(['name','platform'])['ventas_totales'].sum().unstack()

dic_corr={}

# Agrupar por plataforma y calcular la correlación entre 'critic_score' y 'user_score' con 'ventas_totales' para cada grupo
for platform in df_name_platform_without_XOne['platform'].unique():
    df_filtrado = df_name_platform_without_XOne[df_name_platform_without_XOne['platform'] == platform]
    
    if len(df_filtrado) > 1: # solo las filas con información
        correlation_user = df_filtrado['user_score'].corr(df_filtrado['ventas_totales'])
        correlation_critic = df_filtrado['critic_score'].corr(df_filtrado['ventas_totales'])
        dic_corr[platform] = [correlation_user, correlation_critic]
    else:
        dic_corr[platform] = [None, None]  # Omitir cálculo si no hay suficientes datos

# Convertimos el diccionario en un DataFrame
df_corr = pd.DataFrame.from_dict(dic_corr, orient='index', columns=['user_score_correlation', 'critic_score_correlation'])

    # De acuerdo con las correlaciones de los scores de los usuarios con las plataformas, se aprecia que todas las plataformas a excepción de las plataformas Wii, WiiU y PSP tiene valores
    # similares a las de la plataforma XOne, porque estas plataformas tiene una correlacion positiva y son de baja a medoderada correlación. La correlación de la plataforma PSP tiene una 
    # correlación moderada, es decir que las reseñas de los usuarios tiene más relación de acuerdo con las ventas en dicha plataforma.
    
    # De acuerdo con las correlaciones de los scores de los profesionales con las plataformas, en general tienen una correlación moderada positiva, es decir que la relación de estas críticas
    # con las ventas es moderada a excepción de las plataformas PSV y 3DS que es una correlación negativa.
    
# Echa un vistazo a la distribución general de los juegos por género. ¿Qué se puede decir de los géneros más rentables? ¿Puedes generalizar acerca de los géneros con ventas altas y bajas?

    # Calcular la cantidad de juegos y las ventas totales por género
genero_ventas = df.groupby('genre').agg({'name': 'count', 'ventas_totales': 'sum'})
genero_ventas.columns = ['total_juegos', 'ventas_totales']

    # Calcular el promedio de ventas por juego en cada género
genero_ventas['promedio_ventas'] = genero_ventas['ventas_totales'] / genero_ventas['total_juegos']

    # Ordenar por ventas totales para ver los géneros más rentables
genero_ventas = genero_ventas.sort_values(by='ventas_totales', ascending=False)

    # Visualizar la distribución de juegos por género

plt.bar(genero_ventas.index, genero_ventas['ventas_totales'], color='skyblue')
plt.xticks(rotation=45)
plt.xlabel('Género')
plt.ylabel('Ventas Totales (millones)')
plt.title('Ventas Totales por Género')
plt.tight_layout()
plt.show()

    # Visualizar el promedio de ventas por juego para cada género

plt.bar(genero_ventas.index, genero_ventas['promedio_ventas'], color='salmon')
plt.xticks(rotation=45)
plt.xlabel('Género')
plt.ylabel('Promedio de Ventas por Juego (millones)')
plt.title('Promedio de Ventas por Juego por Género')
plt.tight_layout()
plt.show()

    # Se puede apreciar que el género  con más ventas es action y la menor es  strategy. Sin embargo, las ventas promedio por género varía. El mayor promedio lo tiene el género Platform y
    # el menor lo tiene Adventure. Esto quiere decir que los juegos del género Platform son más caros a comparación de los action considerando los que tienen más ventas y promedio por género.

# Paso 4.

# Para cada región (NA, UE, JP) determina:
# Las cinco plataformas principales. Describe las variaciones en sus cuotas de mercado de una región a otra.

    # Agrupar y ordenar plataformas por región
top_platforms_na = df.groupby('platform')['na_sales'].sum().sort_values(ascending=False).head(5)
top_platforms_eu = df.groupby('platform')['eu_sales'].sum().sort_values(ascending=False).head(5)
top_platforms_jp = df.groupby('platform')['jp_sales'].sum().sort_values(ascending=False).head(5)


    # se puede decir que las cuotas de norteameérica son mayores debido probablemente a su popularidad en dicha region. Además, En europa son tambien populares pero no tanto como en Norteamerica.
    # por otro lado, en japón, no son tan vendidos los juegos de las plataformas.
    
# Los cinco géneros principales. Explica la diferencia.
    # Agrupar y ordenar géneros por región
top_genres_na = df.groupby('genre')['na_sales'].sum().sort_values(ascending=False).head(5)
top_genres_eu = df.groupby('genre')['eu_sales'].sum().sort_values(ascending=False).head(5)
top_genres_jp = df.groupby('genre')['jp_sales'].sum().sort_values(ascending=False).head(5)


    # El género Role-playing es el más popular en japón; sin embargo, en las otras regiones, no lo es.
    # El género Action se encuentra como el más requerido en NA y en EU. Como segundo lugar en JP.
    # El género shooter no se encuentra en los principales géneros en JP.
    # El género Platform no se encuentra en los principales géneros en EU.
    # El género RAcing se encuentra en los principales géneros de EU; en cambio en las otras regiones, no.

# Si las clasificaciones de ESRB afectan a las ventas en regiones individuales.

rating_sales_na = df.groupby('rating')['na_sales'].sum().sort_values(ascending=False)
rating_sales_eu = df.groupby('rating')['eu_sales'].sum().sort_values(ascending=False)
rating_sales_jp = df.groupby('rating')['jp_sales'].sum().sort_values(ascending=False)

    # De  acuerdo con los datos mostrados, se puede decir que el rating E, M y T son las clasificaciones más vendidas y varian de region encabezadas por NA.
    # Los rating E10+ son menos populares pero tienen ventas importantes en las regiones de análisis que varia de region en region.
    # También, se puede decir que los rating AO, K-A, EC, RP son las menos vendidas debido que es un mercado más restringido.
    

# Paso 5.

# Las calificaciones promedio de los usuarios para las plataformas Xbox One y PC son las mismas.
# Explica:
# — Cómo formulaste las hipótesis nula y alternativa.
# — Qué criterio utilizaste para probar las hipótesis y por qué.

    # La hipótesis nula sería que uXOne = uPC
    # Elegimos la distribución t-student.
    # Es una distribución de probabilidad similar a la distribución normal en su forma de campana, pero tiene colas más gruesas. 
    # Se utiliza para estimar parámetros de población para tamaños de muestra pequeños o varianzas desconocidas.
    
data_XOne = df[df['platform'] == 'XOne']['user_score']
data_PC = df[df['platform'] == 'PC']['user_score']

    # Nivel de significancia
alpha = 0.05

    # Prueba t para muestras independientes
results = st.ttest_ind(data_XOne, data_PC, equal_var=False)  # Usamos equal_var=False en caso de variaciones desconocidas

    # Mostrar el valor p
print('Valor p:', results.pvalue)

    # Decisión basada en el valor p
if results.pvalue < alpha:
    print("Rechazamos la hipótesis nula: las calificaciones promedio de usuarios son diferentes entre Xbox One y PC")
else:
    print("No podemos rechazar la hipótesis nula: las calificaciones promedio de usuarios son iguales entre Xbox One y PC")

    #Función ttest_ind: Este es el test adecuado para comparar directamente dos grupos independientes (en este caso, data_XOne y data_PC).
    # equal_var=False: Esto permite que la prueba t sea más precisa en caso de varianzas desconocidas o diferentes en las dos muestras.
    
    #Utilizaremos una prueba t para muestras independientes, ya que estamos comparando las medias de dos grupos diferentes (Xbox One y PC) y 
    # asumimos que las calificaciones de usuario de cada grupo son independientes entre sí.
    #Criterio de decisión: Si el valor p obtenido es menor que 
    #, rechazaremos la hipótesis nula; de lo contrario, la aceptaremos.

# — Las calificaciones promedio de los usuarios para los géneros de Acción y Deportes son diferentes.
# Explica:
# — Cómo formulaste las hipótesis nula y alternativa.
# — Qué criterio utilizaste para probar las hipótesis y por qué.

data_Action = df[df['genre'] == 'Action']['user_score']
data_Sports = df[df['genre'] == 'Sports']['user_score']

    # Esto es una prueba de dos colas, ya que estamos interesados en detectar si hay una diferencia en cualquier dirección (mayor o menor).
    # Nivel de significancia
alpha = 0.05

    # Prueba t para muestras independientes
    # Elegimos la prueba t para muestras independientes (ttest_ind), ya que estamos comparando dos grupos independientes (las calificaciones promedio para los géneros de Acción y Deportes) 
    # y no asumimos que las varianzas de los dos grupos sean necesariamente iguales (equal_var=False).
results = st.ttest_ind(data_Action, data_Sports, equal_var=False)  # Usamos equal_var=False en caso de variaciones desconocidas

    # Mostrar el valor p
print('Valor p:', results.pvalue)

    # Decisión basada en el valor p
if results.pvalue < alpha:
    print("Rechazamos la hipótesis nula: las calificaciones promedio de usuarios son diferentes entre Action y Sports")
else:
    print("No podemos rechazar la hipótesis nula: las calificaciones promedio de usuarios son iguales entre Action y Sports")
    
    
    
# Paso 6. Escribe una conclusión general
# Formato: Completa la tarea en Jupyter Notebook. Inserta el código de programación en las celdas code y las explicaciones de texto en las celdas markdown. Aplica formato y agrega encabezados.