// Power Query (M). In Power BI Desktop: Get data > Blank query > Advanced editor,
// paste one block per query, and name the query as shown. First create a text
// parameter "DataFolder" (Home > Manage parameters) pointing to the data\ folder,
// e.g. C:\Users\you\ml-portfolio\operations-reporting-powerbi\data\

// ---- Query name: Cases ----
let
    Source = Csv.Document(File.Contents(DataFolder & "fact_case.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"case_id", type text}, {"client_id", type text}, {"investigator_id", type text},
        {"service_id", type text}, {"open_date", type date}, {"close_date", type date},
        {"due_days", Int64.Type}, {"hours", type number}, {"rush", type logical},
        {"revenue", Currency.Type}, {"cost", Currency.Type},
        {"activity_obtained", type logical}, {"qa_score", Int64.Type}
    }, "en-US")
in
    Typed

// ---- Query name: Invoices ----
let
    Source = Csv.Document(File.Contents(DataFolder & "fact_invoice.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"invoice_id", type text}, {"case_id", type text},
        {"invoice_date", type date}, {"amount", Currency.Type}
    }, "en-US")
in
    Typed

// ---- Query name: Client ----
let
    Source = Csv.Document(File.Contents(DataFolder & "dim_client.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"client_id", type text}, {"client_name", type text},
        {"line_of_business", type text}, {"region", type text}
    })
in
    Typed

// ---- Query name: Investigator ----
let
    Source = Csv.Document(File.Contents(DataFolder & "dim_investigator.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"investigator_id", type text}, {"investigator_name", type text}, {"region", type text},
        {"hire_date", type date}, {"monthly_capacity_hours", Int64.Type}
    }, "en-US")
in
    Typed

// ---- Query name: Service ----
let
    Source = Csv.Document(File.Contents(DataFolder & "dim_service.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Headers, {
        {"service_id", type text}, {"service", type text}, {"bill_rate", Currency.Type},
        {"cost_rate", Currency.Type}, {"typical_hours", type number}
    }, "en-US")
in
    Typed
