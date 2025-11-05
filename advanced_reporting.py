"""
Advanced Reporting System
Generate comprehensive reports in PDF, Excel, Word formats
"""

import sqlite3
from datetime import datetime, timedelta
from typing import List, Dict, Optional
from pathlib import Path
import json
import logging


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AdvancedReportGenerator:
    """Generate advanced reports in multiple formats"""

    def __init__(self, db_path: str = "incidents.db"):
        self.db_path = db_path

    def generate_pdf_report(
        self,
        output_path: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        include_images: bool = True,
        include_charts: bool = True
    ) -> bool:
        """Generate comprehensive PDF report"""
        try:
            from reportlab.lib.pagesizes import letter, A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
            from reportlab.lib import colors
            from reportlab.lib.enums import TA_CENTER, TA_LEFT
            import matplotlib.pyplot as plt
            import tempfile

            # Get data
            incidents = self._get_incidents(start_date, end_date)
            stats = self._get_statistics(start_date, end_date)

            # Create PDF
            doc = SimpleDocTemplate(output_path, pagesize=letter)
            story = []
            styles = getSampleStyleSheet()

            # Title
            title_style = ParagraphStyle(
                'CustomTitle',
                parent=styles['Heading1'],
                fontSize=24,
                textColor=colors.HexColor('#2c3e50'),
                spaceAfter=30,
                alignment=TA_CENTER
            )

            story.append(Paragraph("Incident Detection System Report", title_style))
            story.append(Spacer(1, 0.3*inch))

            # Report metadata
            metadata_data = [
                ['Report Generated:', datetime.now().strftime('%Y-%m-%d %H:%M:%S')],
                ['Period:', f"{start_date.strftime('%Y-%m-%d') if start_date else 'All time'} to {end_date.strftime('%Y-%m-%d') if end_date else 'Now'}"],
                ['Total Incidents:', str(len(incidents))]
            ]

            metadata_table = Table(metadata_data, colWidths=[2*inch, 4*inch])
            metadata_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#ecf0f1')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
                ('GRID', (0, 0), (-1, -1), 1, colors.grey)
            ]))

            story.append(metadata_table)
            story.append(Spacer(1, 0.5*inch))

            # Executive Summary
            story.append(Paragraph("Executive Summary", styles['Heading2']))
            summary_text = f"""
            This report covers incident detection analysis for the specified period.
            A total of {len(incidents)} incidents were detected across all cameras.
            The most common incident type was {stats['most_common_type']} with {stats['most_common_count']} occurrences.
            Average confidence score: {stats['avg_confidence']:.2%}.
            """
            story.append(Paragraph(summary_text, styles['BodyText']))
            story.append(Spacer(1, 0.3*inch))

            # Statistics table
            if include_charts:
                story.append(PageBreak())
                story.append(Paragraph("Statistical Analysis", styles['Heading2']))

                # Create charts
                chart_files = []

                # Incident types pie chart
                if stats['by_type']:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.pie(
                        stats['by_type'].values(),
                        labels=stats['by_type'].keys(),
                        autopct='%1.1f%%',
                        startangle=90
                    )
                    ax.set_title('Incidents by Type')
                    chart_path = tempfile.mktemp(suffix='.png')
                    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
                    plt.close()
                    chart_files.append(chart_path)

                    story.append(Image(chart_path, width=6*inch, height=4.5*inch))
                    story.append(Spacer(1, 0.3*inch))

                # Incidents over time
                if stats['by_date']:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    dates = list(stats['by_date'].keys())
                    counts = list(stats['by_date'].values())
                    ax.plot(dates, counts, marker='o', linewidth=2, markersize=8)
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Incident Count')
                    ax.set_title('Incidents Over Time')
                    ax.grid(True, alpha=0.3)
                    plt.xticks(rotation=45)
                    chart_path = tempfile.mktemp(suffix='.png')
                    plt.savefig(chart_path, dpi=150, bbox_inches='tight')
                    plt.close()
                    chart_files.append(chart_path)

                    story.append(Image(chart_path, width=7*inch, height=4*inch))

            # Detailed incidents table
            story.append(PageBreak())
            story.append(Paragraph("Detailed Incident Log", styles['Heading2']))

            if incidents:
                # Table header
                incident_data = [['ID', 'Type', 'Time', 'Confidence', 'Source']]

                # Add incidents (limit to first 100 for readability)
                for incident in incidents[:100]:
                    incident_data.append([
                        str(incident['id']),
                        incident['type'],
                        incident['timestamp'][:19],  # Remove microseconds
                        f"{incident['confidence']:.2%}",
                        incident['source'][:20]  # Truncate long sources
                    ])

                incident_table = Table(incident_data, colWidths=[0.5*inch, 1.5*inch, 1.5*inch, 1*inch, 2*inch])
                incident_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#3498db')),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
                    ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, 0), 10),
                    ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                    ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
                    ('GRID', (0, 0), (-1, -1), 1, colors.grey),
                    ('FONTSIZE', (0, 1), (-1, -1), 8),
                ]))

                story.append(incident_table)

                if len(incidents) > 100:
                    story.append(Spacer(1, 0.2*inch))
                    story.append(Paragraph(
                        f"Note: Showing first 100 of {len(incidents)} incidents",
                        styles['Italic']
                    ))

            # Build PDF
            doc.build(story)

            # Cleanup temp files
            for chart_file in chart_files:
                try:
                    Path(chart_file).unlink()
                except:
                    pass

            logger.info(f"PDF report generated: {output_path}")
            return True

        except Exception as e:
            logger.error(f"PDF generation error: {e}")
            return False

    def generate_excel_report(
        self,
        output_path: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> bool:
        """Generate Excel report with multiple sheets"""
        try:
            import openpyxl
            from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
            from openpyxl.chart import PieChart, BarChart, LineChart, Reference

            # Get data
            incidents = self._get_incidents(start_date, end_date)
            stats = self._get_statistics(start_date, end_date)

            # Create workbook
            wb = openpyxl.Workbook()

            # Summary sheet
            ws_summary = wb.active
            ws_summary.title = "Summary"

            # Header
            ws_summary['A1'] = "Incident Detection System Report"
            ws_summary['A1'].font = Font(size=16, bold=True, color="FFFFFF")
            ws_summary['A1'].fill = PatternFill(start_color="2C3E50", end_color="2C3E50", fill_type="solid")
            ws_summary.merge_cells('A1:D1')

            # Metadata
            ws_summary['A3'] = "Report Generated:"
            ws_summary['B3'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            ws_summary['A4'] = "Period:"
            ws_summary['B4'] = f"{start_date.strftime('%Y-%m-%d') if start_date else 'All time'} to {end_date.strftime('%Y-%m-%d') if end_date else 'Now'}"
            ws_summary['A5'] = "Total Incidents:"
            ws_summary['B5'] = len(incidents)

            # Statistics
            ws_summary['A7'] = "Statistics"
            ws_summary['A7'].font = Font(size=14, bold=True)

            row = 8
            ws_summary.append(['Incident Type', 'Count', 'Percentage'])
            for cell in ws_summary[row]:
                cell.font = Font(bold=True)
                cell.fill = PatternFill(start_color="3498DB", end_color="3498DB", fill_type="solid")
                cell.font = Font(color="FFFFFF", bold=True)

            for inc_type, count in stats['by_type'].items():
                row += 1
                pct = (count / len(incidents)) * 100 if incidents else 0
                ws_summary.append([inc_type, count, f"{pct:.1f}%"])

            # Incidents sheet
            ws_incidents = wb.create_sheet("Incidents")
            ws_incidents.append(['ID', 'Type', 'Timestamp', 'Source', 'Confidence', 'Frame', 'Details'])

            # Header styling
            for cell in ws_incidents[1]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="3498DB", end_color="3498DB", fill_type="solid")
                cell.alignment = Alignment(horizontal='center')

            # Add incidents
            for incident in incidents:
                ws_incidents.append([
                    incident['id'],
                    incident['type'],
                    incident['timestamp'],
                    incident['source'],
                    incident['confidence'],
                    incident['frame_number'],
                    incident.get('details', '')
                ])

            # Auto-adjust column widths
            for ws in [ws_summary, ws_incidents]:
                for column in ws.columns:
                    max_length = 0
                    column = list(column)
                    for cell in column:
                        try:
                            if len(str(cell.value)) > max_length:
                                max_length = len(cell.value)
                        except:
                            pass
                    adjusted_width = min(max_length + 2, 50)
                    ws.column_dimensions[column[0].column_letter].width = adjusted_width

            # Save workbook
            wb.save(output_path)

            logger.info(f"Excel report generated: {output_path}")
            return True

        except Exception as e:
            logger.error(f"Excel generation error: {e}")
            return False

    def generate_csv_report(
        self,
        output_path: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> bool:
        """Generate CSV report"""
        try:
            import csv

            incidents = self._get_incidents(start_date, end_date)

            with open(output_path, 'w', newline='') as f:
                writer = csv.writer(f)

                # Header
                writer.writerow([
                    'ID', 'Type', 'Timestamp', 'Source', 'Confidence',
                    'Frame Number', 'Details', 'Image Path'
                ])

                # Data
                for incident in incidents:
                    writer.writerow([
                        incident['id'],
                        incident['type'],
                        incident['timestamp'],
                        incident['source'],
                        incident['confidence'],
                        incident['frame_number'],
                        incident.get('details', ''),
                        incident.get('image_path', '')
                    ])

            logger.info(f"CSV report generated: {output_path}")
            return True

        except Exception as e:
            logger.error(f"CSV generation error: {e}")
            return False

    def generate_json_report(
        self,
        output_path: str,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> bool:
        """Generate JSON report"""
        try:
            incidents = self._get_incidents(start_date, end_date)
            stats = self._get_statistics(start_date, end_date)

            report = {
                'generated_at': datetime.now().isoformat(),
                'period': {
                    'start': start_date.isoformat() if start_date else None,
                    'end': end_date.isoformat() if end_date else None
                },
                'statistics': stats,
                'incidents': incidents
            }

            with open(output_path, 'w') as f:
                json.dump(report, f, indent=2)

            logger.info(f"JSON report generated: {output_path}")
            return True

        except Exception as e:
            logger.error(f"JSON generation error: {e}")
            return False

    def _get_incidents(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> List[Dict]:
        """Get incidents from database"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()

        query = "SELECT * FROM incidents WHERE 1=1"
        params = []

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date.isoformat())

        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date.isoformat())

        query += " ORDER BY timestamp DESC"

        cursor.execute(query, params)
        rows = cursor.fetchall()
        conn.close()

        return [dict(row) for row in rows]

    def _get_statistics(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> Dict:
        """Get statistics"""
        incidents = self._get_incidents(start_date, end_date)

        if not incidents:
            return {
                'total_incidents': 0,
                'by_type': {},
                'by_date': {},
                'avg_confidence': 0,
                'most_common_type': None,
                'most_common_count': 0
            }

        # By type
        by_type = {}
        for incident in incidents:
            inc_type = incident['type']
            by_type[inc_type] = by_type.get(inc_type, 0) + 1

        # By date
        by_date = {}
        for incident in incidents:
            date = incident['timestamp'][:10]  # YYYY-MM-DD
            by_date[date] = by_date.get(date, 0) + 1

        # Average confidence
        avg_confidence = sum(incident['confidence'] for incident in incidents) / len(incidents)

        # Most common type
        most_common_type = max(by_type.items(), key=lambda x: x[1])

        return {
            'total_incidents': len(incidents),
            'by_type': by_type,
            'by_date': by_date,
            'avg_confidence': avg_confidence,
            'most_common_type': most_common_type[0],
            'most_common_count': most_common_type[1]
        }
