///////////////////////////////////////////////////////////////////////////////
//
// File: DOModeOverlaps.cpp
//
// For more information, please see: http://www.nektar.info
//
// The MIT License
//
// Copyright (c) 2006 Division of Applied Mathematics, Brown University (USA),
// Department of Aeronautics, Imperial College London (UK), and Scientific
// Computing and Imaging Institute, University of Utah (USA).
//
// Permission is hereby granted, free of charge, to any person obtaining a
// copy of this software and associated documentation files (the "Software"),
// to deal in the Software without restriction, including without limitation
// the rights to use, copy, modify, merge, publish, distribute, sublicense,
// and/or sell copies of the Software, and to permit persons to whom the
// Software is furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included
// in all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
// OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
// THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
// FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
// DEALINGS IN THE SOFTWARE.
//
// Description: O_ij = <u_i(archive n), u_j(archive n-1)> between the DO modes
//              of consecutive DOArchive files of one run (2D, quadrilaterals).
//
// Usage: DOModeOverlaps geometry.xml casefile.xml LIST OUT
//   LIST  text file, one archive path per line, in the order of the run
//         (...do_NNNNNN.fld, a file or a directory)
//   OUT   text file written, one line per archive that could be read:
//           step  step_of_the_other_archive  O_00 O_01 ... (S*S values, row i
//           then column j), 17 significant digits
//         the other archive is the previous line of LIST; for the first line
//         of LIST, and after an archive that could not be read, it is the
//         archive itself (step_of_the_other_archive = step, O the Gram matrix)
//
// The modes are read as DORestartFile reads them (mode_<i>_<variable>,
// ExtractDataToCoeffs, BwdTrans) and <f, g> = sum_q w_q J_q (f_u g_u + f_v
// g_v)_q with the weights of DOVelocityCorrectionScheme (m_physWeights).
// Only the list file and the archives are read; only OUT is written.
//
///////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <filesystem>

#include <LibUtilities/BasicUtils/FieldIO.h>
#include <LibUtilities/BasicUtils/SessionReader.h>
#include <LibUtilities/BasicUtils/Vmath.hpp>
#include <MultiRegions/ContField.h>
#include <SpatialDomains/GeomFactors.h>
#include <SpatialDomains/MeshGraphIO.h>

using namespace std;
using namespace Nektar;

// the step NNNNNN of ...do_NNNNNN.fld, -1 if the name has another form
static long StepOf(const string &path)
{
    const size_t a = path.rfind(".do_"), b = path.rfind(".fld");
    if (a == string::npos || b == string::npos || b <= a + 4)
    {
        return -1;
    }
    return atol(path.substr(a + 4, b - a - 4).c_str());
}

int main(int argc, char *argv[])
{
    if (argc != 5)
    {
        cerr << "Usage: DOModeOverlaps geometry.xml casefile.xml LIST OUT"
             << endl;
        return 1;
    }
    const string listName = argv[3], outName = argv[4];

    LibUtilities::SessionReaderSharedPtr session =
        LibUtilities::SessionReader::CreateInstance(3, argv);
    SpatialDomains::MeshGraphSharedPtr graph =
        SpatialDomains::MeshGraphIO::Read(session);

    const int S = (int)session->GetParameter("DOModes");
    const string var[2] = {"u", "v"};
    MultiRegions::ContFieldSharedPtr field =
        MemoryManager<MultiRegions::ContField>::AllocateSharedPtr(
            session, graph, var[0]);
    const int nPhys   = field->GetTotPoints();
    const int nCoeffs = field->GetNcoeffs();

    // w_q J_q, as DOVelocityCorrectionScheme builds m_physWeights
    Array<OneD, NekDouble> w(nPhys, 0.0);
    for (int e = 0; e < field->GetExpSize(); ++e)
    {
        auto exp      = field->GetExp(e);
        const int off = field->GetPhys_Offset(e);
        const int nqe = exp->GetTotPoints();
        ASSERTL0(exp->DetShapeType() == LibUtilities::eQuadrilateral,
                 "DOModeOverlaps: quadrilateral elements only.");
        const int nq0   = exp->GetBasis(0)->GetNumPoints();
        const int nq1   = exp->GetBasis(1)->GetNumPoints();
        const auto &w0  = exp->GetBasis(0)->GetW();
        const auto &w1  = exp->GetBasis(1)->GetW();
        auto *gf        = exp->GetGeomFactors();
        const auto &jac = gf->GetJac();
        const bool deformed = (gf->GetGtype() == SpatialDomains::eDeformed);
        int q = 0;
        for (int k1 = 0; k1 < nq1; ++k1)
        {
            for (int k0 = 0; k0 < nq0; ++k0, ++q)
            {
                w[off + q] = w0[k0] * w1[k1] * (deformed ? jac[q] : jac[0]);
            }
        }
        Array<OneD, NekDouble> ones(nqe, 1.0);
        const NekDouble vol = exp->Integral(ones);
        const NekDouble sum = Vmath::Vsum(nqe, w.data() + off, 1);
        ASSERTL0(std::abs(sum - vol) <= 1e-10 * std::abs(vol),
                 "DOModeOverlaps: the weights of an element do not sum to "
                 "its area.");
    }

    vector<string> archives;
    {
        ifstream in(listName);
        ASSERTL0(in.good(), "DOModeOverlaps: cannot read " + listName);
        string line;
        while (getline(in, line))
        {
            if (!line.empty())
            {
                archives.push_back(line);
            }
        }
    }

    // modes of one archive at the quadrature points: (i*2 + c)*nPhys
    const size_t len = (size_t)S * 2 * nPhys;
    Array<OneD, NekDouble> cur(len), prev(len), coeffs(nCoeffs);
    auto load = [&](const string &path, Array<OneD, NekDouble> &out) -> bool {
        namespace fs = std::filesystem;
        if (!fs::exists(path) ||
            (fs::is_directory(path) && !fs::exists(fs::path(path) / "Info.xml")))
        {
            return false;
        }
        try
        {
            vector<LibUtilities::FieldDefinitionsSharedPtr> def;
            vector<vector<NekDouble>> data;
            LibUtilities::FieldMetaDataMap meta;
            LibUtilities::FieldIOSharedPtr fio =
                LibUtilities::FieldIO::CreateForFile(session, path);
            fio->Import(path, def, data, meta);
            for (int m = 0; m < S; ++m)
            {
                for (int c = 0; c < 2; ++c)
                {
                    string name = "mode_" + to_string(m) + "_" + var[c];
                    Vmath::Zero(nCoeffs, coeffs, 1);
                    bool found = false;
                    for (size_t i = 0; i < def.size(); ++i)
                    {
                        const auto &flds = def[i]->m_fields;
                        if (find(flds.begin(), flds.end(), name) == flds.end())
                        {
                            continue;
                        }
                        field->ExtractDataToCoeffs(def[i], data[i], name,
                                                   coeffs);
                        found = true;
                    }
                    if (!found)
                    {
                        return false;
                    }
                    Array<OneD, NekDouble> phys(
                        nPhys, out.data() + ((size_t)m * 2 + c) * nPhys,
                        eArrayWrapper);
                    field->BwdTrans(coeffs, phys);
                }
            }
        }
        catch (...)
        {
            return false;
        }
        return true;
    };

    FILE *out = fopen(outName.c_str(), "w");
    ASSERTL0(out, "DOModeOverlaps: cannot write " + outName);
    bool havePrev = false;
    long prevStep = -1;
    int nRead     = 0;
    Array<OneD, NekDouble> wu(2 * (size_t)nPhys);
    for (const auto &path : archives)
    {
        const long step = StepOf(path);
        if (step < 0 || !load(path, cur))
        {
            cerr << "not read: " << path << endl;
            havePrev = false;
            continue;
        }
        ++nRead;
        const Array<OneD, NekDouble> &other = havePrev ? prev : cur;
        fprintf(out, "%ld %ld", step, havePrev ? prevStep : step);
        for (int i = 0; i < S; ++i)
        {
            // w times mode i of this archive, both components
            Vmath::Vmul(nPhys, w.data(), 1, cur.data() + (size_t)i * 2 * nPhys,
                        1, wu.data(), 1);
            Vmath::Vmul(nPhys, w.data(), 1,
                        cur.data() + ((size_t)i * 2 + 1) * nPhys, 1,
                        wu.data() + nPhys, 1);
            for (int j = 0; j < S; ++j)
            {
                const NekDouble o = Vmath::Dot(
                    2 * nPhys, wu.data(), other.data() + (size_t)j * 2 * nPhys);
                fprintf(out, " %.17g", o);
            }
        }
        fprintf(out, "\n");
        fflush(out);
        Vmath::Vcopy(len, cur.data(), 1, prev.data(), 1);
        prevStep = step;
        havePrev = true;
    }
    fclose(out);
    cout << "DOModeOverlaps: " << nRead << " of " << archives.size()
         << " archives read, S = " << S << ", written " << outName << endl;
    session->Finalise();
    return 0;
}
