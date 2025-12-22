#### Diccionario de datos

* `FL_DATE`: fecha del vuelo (formato yy/mm/dd)
* `OP_CARRIER`: identificador de la aerolínea operadora
* `OP_CARRIER_FL_NUM`: número de vuelo asignado por la aerolínea
* `ORIGIN`: código del aeropuerto de origen
* `DEST`: código del aeropuerto de destino
* `CRS_DEP_TIME`: hora de salida programada
* `DEP_TIME`: hora real de salida
* `DEP_DELAY`: retraso total en la salida, en minutos
* `TAXI_OUT`: tiempo transcurrido desde la salida de la puerta de embarque hasta el despegue
* `WHEELS_OFF`: momento en que las ruedas del avión dejan el suelo
* `WHEELS_ON`: momento en que las ruedas del avión tocan el suelo en destino
* `TAXI_IN`: tiempo transcurrido desde el aterrizaje hasta la llegada a la puerta de desembarque
* `CRS_ARR_TIME`: hora de llegada programada
* `ARR_TIME`: hora real de llegada
* `ARR_DELAY`: retraso total en la llegada, en minutos
* `CANCELLED`: indicador de vuelo cancelado (1 = cancelado, 0 = no cancelado)
* `CANCELLATION_CODE`: motivo de la cancelación del vuelo

  * A: aerolínea / transportista
  * B: condiciones climáticas
  * C: sistema aéreo nacional
  * D: seguridad
* `DIVERTED`: indicador de desvío del vuelo (1 = desviado, 0 = no desviado)
* `CRS_ELAPSED_TIME`: tiempo total de vuelo planificado, en minutos
* `ACTUAL_ELAPSED_TIME`: tiempo total real del viaje (AIR_TIME + TAXI_IN + TAXI_OUT)
* `AIR_TIME`: tiempo de vuelo efectivo entre el despegue y el aterrizaje
* `DISTANCE`: distancia entre el aeropuerto de origen y el de destino
* `CARRIER_DELAY`: retraso causado por la aerolínea, en minutos
* `WEATHER_DELAY`: retraso causado por condiciones climáticas, en minutos
* `NAS_DELAY`: retraso causado por el sistema aéreo nacional, en minutos
* `SECURITY_DELAY`: retraso causado por motivos de seguridad, en minutos
* `LATE_AIRCRAFT_DELAY`: retraso causado por la llegada tardía de la aeronave
* `Unnamed: 27`: columna sin información relevante (descartable)