class TFMIoTError(Exception):
    pass

class DataValidationError(TFMIoTError):
    pass

class ModelNotFoundError(TFMIoTError):
    pass

class PredictionError(TFMIoTError):
    pass

class ConfigurationError(TFMIoTError):
    pass
