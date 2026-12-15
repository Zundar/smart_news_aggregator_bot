# Technical debt

Открытого долга по pytest collection нет: 2026-09-06 импорт ручной RSS-диагностики
изолирован от stdout/network. Устаревшие тесты используют текущий scoring contract
и явные fixtures конфигурации модели/кнопок. Полный pytest восстановлен в pre-push и CI.
