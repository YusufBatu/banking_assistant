from decimal import Decimal
from typing import Optional
from pydantic import BaseModel, Field


class FinancialRecord(BaseModel):
    """Structured financial fee record extracted from bank tariff documents."""

    bank: str
    category: Optional[str] = None
    transaction_type: Optional[str] = None
    channel: Optional[str] = None
    section_title: Optional[str] = None
    section_path: Optional[str] = None
    description: str
    fee: Optional[Decimal] = None
    currency: Optional[str] = None
    minimum_fee: Optional[Decimal] = None
    maximum_fee: Optional[Decimal] = None
    percentage_fee: Optional[Decimal] = None
    minimum_percentage_fee: Optional[Decimal] = None
    maximum_percentage_fee: Optional[Decimal] = None
    conditions: Optional[str] = None
    document_id: str
    filename: str
    page: int = Field(..., ge=1)
    publication_date: Optional[str] = None
    effective_date: Optional[str] = None
    source_updated_date: Optional[str] = None
    record_type: str = "table_row"
    raw_text: str
