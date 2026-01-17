from pydantic import BaseModel, Field, field_validator, model_validator
from datetime import datetime
from typing_extensions import Self

class FlightInput(BaseModel):
    aerolinea: str = Field(description="Codigo IATA de aerolínea (2-3 letras mayusculas)", examples=["OH"], pattern="^[A-Z]{2,3}$")
    origen: str = Field(description="Código IATA aeropuerto origen (3 letras)", examples=["ABE"], pattern="^[A-Z]{3}$" )
    destino: str = Field(description="Código IATA aeropuerto destino (3 letras)", examples=["CLT"], pattern="^[A-Z]{3}$")
    fecha_partida: datetime = Field(description="Fecha y hora de partida", examples=["2026-07-28T08:30:00"])
    distancia: float = Field(description="Distancia de vuelo (millas)", examples=[1105.0], gt=0, lt=6000)
    fecha_llegada: datetime = Field(description="Fecha y hora de llegada", examples=["2026-07-28T12:25:00"])
    fl_num: int = Field(description="Numero de vuelo", examples=[2963], ge=1, le=9999)
    dot_cod: int = Field(description="Codigo DOT de la aerolínea (USA)", examples=[19393], ge=1)


    @model_validator(mode='after')
    def validate_dates(self) -> Self:
        """Valida que fecha_llegada > fecha_partida"""
        if self.fecha_llegada <= self.fecha_partida:
            raise ValueError(
                "fecha_llegada debe ser posterior a fecha_partida"
            )
        
        # Validar que vuelo no sea demasiado corto o largo
        duracion_horas = (self.fecha_llegada - self.fecha_partida).total_seconds() / 3600
        if duracion_horas < 0.5:
            raise ValueError("Duración de vuelo demasiado corta (< 30 min)")
        if duracion_horas > 30:
            raise ValueError("Duración de vuelo demasiado larga (> 30 horas)")
        return self
    
    @field_validator('origen', 'destino')
    @classmethod
    def validate_different_airports(cls, v, info):
        """Valida que origen != destino"""
        if info.field_name == 'destino' and 'origen' in info.data:
            if v == info.data['origen']:
                raise ValueError("origen y destino deben ser diferentes")
        return v
    
class PredictionOutput(BaseModel):
    prevision: str = Field(description="Predicción de estado del vuelo", pattern="^(Retrasado|A Tiempo)$")
    probabilidad: float = Field(description="Probabilidad de retraso (valor entre 0.0 y 1.0)", examples=[0.7234])