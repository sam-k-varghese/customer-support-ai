
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.services.ticket_service import TicketService
from app.schemas.ticket import TicketCreate, TicketResponse


router = APIRouter(
    prefix="/tickets",
    tags=["Tickets"],
)


@router.post("/", response_model=TicketResponse, status_code=201)
def create_ticket(
    ticket_data: TicketCreate,
    db: Session = Depends(get_db),
):
    service = TicketService(db)

    return service.create_ticket(ticket_data)


@router.get("/", response_model=list[TicketResponse])
def get_tickets(
    limit: int = 50,
    db: Session = Depends(get_db),
):
    service = TicketService(db)

    return service.get_tickets(limit)


@router.get("/{ticket_id}", response_model=TicketResponse)
def get_ticket(
    ticket_id: str,
    db: Session = Depends(get_db),
):
    service = TicketService(db)

    ticket = service.get_ticket(ticket_id)

    if not ticket:
        raise HTTPException(
            status_code=404,
            detail="Ticket not found",
        )

    return ticket
