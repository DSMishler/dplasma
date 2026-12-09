/*
 * Copyright (c) 2009-2024 The University of Tennessee and The University
 *                         of Tennessee Research Foundation.  All rights
 *                         reserved.
 */

/*
 * @precisions normal z -> z d c s
 */

#include "common.h"
#include "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"
#include "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h"

static int check_solution( parsec_context_t *parsec, int loud,
                           dplasma_enum_t uplo, dplasma_enum_t trans,
                           dplasma_complex64_t alpha, int Am, int An, int Aseed,
                           dplasma_complex64_t beta,  int M,  int N,  int Cseed,
                           parsec_matrix_sym_block_cyclic_t *dcCfinal );

int main(int argc, char ** argv)
{
    // printf("[**] zsyrk pcc testing [**]\n");
    parsec_context_t* parsec;
    int iparam[IPARAM_SIZEOF];
    int ret = 0;
    int Aseed = 3872;
    int Cseed = 2873;
    // dplasma_complex64_t alpha =  3.5 - I * 4.2;
    // dplasma_complex64_t beta  = -2.8 + I * 0.7;
    dplasma_complex64_t alpha = 1;
    dplasma_complex64_t beta  = 0;

    /* Set defaults for non argv iparams */
    iparam_default_gemm(iparam);
    iparam_default_ibnbmb(iparam, 0, 200, 200);

    // create the output file now
    FILE *f = fopen("PCC_output.bytes", "w");
    fclose(f);
    // and timing files
    f = fopen("timing_data/compute_begin.txt", "w");
    fclose(f);
    f = fopen("timing_data/preread_begin.txt", "w");
    fclose(f);
    f = fopen("timing_data/input_begin.txt", "w");
    fclose(f);
    f = fopen("timing_data/output_begin.txt", "w");
    fclose(f);
    f = fopen("timing_data/preprocess_begin.txt", "w");
    fclose(f);
    f = fopen("timing_data/compute_end.txt", "w");
    fclose(f);
    f = fopen("timing_data/preread_end.txt", "w");
    fclose(f);
    f = fopen("timing_data/input_end.txt", "w");
    fclose(f);
    f = fopen("timing_data/output_end.txt", "w");
    fclose(f);
    f = fopen("timing_data/preprocess_end.txt", "w");
    fclose(f);


    /* Initialize PaRSEC */
    parsec = setup_parsec(argc, argv, iparam);
    PASTE_CODE_IPARAM_LOCALS(iparam);

    // printf("LDC? %d\n", LDC);
    // printf("NB MB? %d %d\n", NB, MB);
    M = N;
    LDC = max(LDC, N);

    if(N/NB>9999)
    {
        printf("error: the jdf assumes nt<=9999, but N=%d\n", N);
    }
    if(M/MB>9999)
    {
        printf("error: the jdf assumes mt<=9999, but M=%d\n", N);
    }



    if(!check)
    {
        dplasma_enum_t trans = dplasmaNoTrans;
        int Am = ( trans == dplasmaNoTrans ? N : K );
        int An = ( trans == dplasmaNoTrans ? K : N );
        LDA = max(LDA, Am);

        PASTE_CODE_FLOPS(FLOPS_ZSYRK, ((DagDouble_t)K, (DagDouble_t)N));

        PASTE_CODE_ALLOCATE_MATRIX(dcA, 1,
            parsec_matrix_block_cyclic, (&dcA, PARSEC_MATRIX_COMPLEX_DOUBLE, PARSEC_MATRIX_TILE,
                                   rank, MB, NB, Am, An, 0, 0,
                                   Am, An, P, nodes/P, KP, KQ, IP, JQ));

        PASTE_CODE_ALLOCATE_MATRIX(dcC, 1,
            parsec_matrix_sym_block_cyclic, (&dcC, PARSEC_MATRIX_COMPLEX_DOUBLE,
                                       rank, MB, NB, N, N, 0, 0,
                                       N, N, P, nodes/P, uplo));

        /* matrix generation */
        printf("size_n: %d\n", N);
        printf("size_k: %d\n", K);
        // printf("kernel loaded!\n");
        // printf("generating matrices!\n");
        if(loud > 2) printf("+++ Generate matrices ... ");
        // void matrix_stats(parsec_tiled_matrix_t * pdcA)
        // {
            // printf("matrix stats for matrix\n");
            // printf("lm: %d\n", pdcA->lm);
            // printf("ln: %d\n", pdcA->ln);
            // return;
        // }
        /* we don't need to generate the matrix because we will read it in later */
        // TODO: do we need this?
        dplasma_zplrnt( parsec, 0, (parsec_tiled_matrix_t *)&dcA,  Aseed);
        // printf("generated A! Now C...\n");
        /* same for C, since we'll write to it */
        dplasma_zplgsy( parsec, 0., uplo, (parsec_tiled_matrix_t *)&dcC, Cseed);
        if(loud > 2) printf("Done\n");
        // printf("matrices up! Enqueue-ing kernel!\n");

        // printf("%f %f\n", alpha, beta);
        // printf("printing A\n");
        // dplasma_zprint( parsec, PARSEC_MATRIX_FULL, (parsec_tiled_matrix_t *)&dcA);
        // printf("printing C\n");
        // dplasma_zprint( parsec, uplo, (parsec_tiled_matrix_t *)&dcC);

        /* Create PaRSEC */
        PASTE_CODE_ENQUEUE_KERNEL(parsec, zsyrk_pcctest,
                                  (uplo, trans,
                                   alpha, (parsec_tiled_matrix_t *)&dcA,
                                   beta,  (parsec_tiled_matrix_t *)&dcC) );

        // printf("Kernel enqueue-ed.\n");
        /* lets rock! */
        PASTE_CODE_PROGRESS_KERNEL(parsec, zsyrk_pcctest);
        // printf("Kernel progress-ed.\n");

        dplasma_zsyrk_pcctest_Destruct( PARSEC_zsyrk_pcctest );
        // printf("Kernel destructed.\n");

        // printf("printing C\n");
        // dplasma_zprint( parsec, uplo, (parsec_tiled_matrix_t *)&dcC);
        // printf("freeing A\n");
        parsec_data_free(dcA.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA);
        // printf("freed A\n");
        parsec_data_free(dcC.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcC);
    }
    else
    {
        int u, t;
        int info_solution;

        PASTE_CODE_ALLOCATE_MATRIX(dcC2, check,
            parsec_matrix_block_cyclic, (&dcC2, PARSEC_MATRIX_COMPLEX_DOUBLE, PARSEC_MATRIX_TILE,
                                   rank, MB, NB, LDC, N, 0, 0,
                                   N, N, P, nodes/P, KP, KQ, IP, JQ));
        if (loud > 2) printf("Generate matrices ... ");
        dplasma_zplrnt( parsec, 0, (parsec_tiled_matrix_t *)&dcC2, Cseed);
        if (loud > 2) printf("Done\n");

        for (u=0; u<2; u++) {
            PASTE_CODE_ALLOCATE_MATRIX(dcC, 1,
                parsec_matrix_sym_block_cyclic, (&dcC, PARSEC_MATRIX_COMPLEX_DOUBLE,
                                           rank, MB, NB, LDC, N, 0, 0,
                                           N, N, P, nodes/P, uplos[u]));

            for (t=0; t<2; t++) {

                /* initializing matrix structure */
                int Am = ( trans[t] == dplasmaNoTrans ? N : K );
                int An = ( trans[t] == dplasmaNoTrans ? K : N );
                LDA = max(LDA, Am);

                PASTE_CODE_ALLOCATE_MATRIX(dcA, 1,
                    parsec_matrix_block_cyclic, (&dcA, PARSEC_MATRIX_COMPLEX_DOUBLE, PARSEC_MATRIX_TILE,
                                           rank, MB, NB, LDA, An, 0, 0,
                                           Am, An, P, nodes/P, KP, KQ, IP, JQ));

                if (loud > 2) printf("Generate matrices ... ");
                dplasma_zplrnt( parsec, 0, (parsec_tiled_matrix_t *)&dcA, Aseed);
                dplasma_zlacpy( parsec, uplos[u],
                                (parsec_tiled_matrix_t *)&dcC2, (parsec_tiled_matrix_t *)&dcC );
                if (loud > 2) printf("Done\n");

                /* Compute */
                if (loud > 2) printf("Compute ... ... ");
                dplasma_zsyrk(parsec, uplos[u], trans[t],
                              alpha, (parsec_tiled_matrix_t *)&dcA,
                              beta,  (parsec_tiled_matrix_t *)&dcC);
                if (loud > 2) printf("Done\n");

                /* Check the solution */
                info_solution = check_solution(parsec, rank == 0 ? loud : 0,
                                               uplos[u], trans[t],
                                               alpha, Am, An, Aseed,
                                               beta,  N,  N,  Cseed,
                                               &dcC);

                if ( rank == 0 ) {
                    if (info_solution == 0) {
                        printf(" ---- TESTING ZSYRK_pcctest (%s, %s) ...... PASSED !\n",
                               uplostr[u], transstr[t]);
                    }
                    else {
                        printf(" ---- TESTING ZSYRK_pcctest (%s, %s) ... FAILED !\n",
                               uplostr[u], transstr[t]);
                        ret |= 1;
                    }
                    printf("***************************************************\n");
                }

                parsec_data_free(dcA.mat);
                parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA);
            }
            parsec_data_free(dcC.mat);
            parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcC);
        }

        parsec_data_free(dcC2.mat);
        parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcC2);
    }

    cleanup_parsec(parsec, iparam);

    return ret;
}


/**********************************
 * static functions
 **********************************/

/*------------------------------------------------------------------------
 *  Check the accuracy of the solution
 */
static int check_solution( parsec_context_t *parsec, int loud,
                           dplasma_enum_t uplo, dplasma_enum_t trans,
                           dplasma_complex64_t alpha, int Am, int An, int Aseed,
                           dplasma_complex64_t beta,  int M,  int N,  int Cseed,
                           parsec_matrix_sym_block_cyclic_t *dcCfinal )
{
    int info_solution = 1;
    double Anorm, Cinitnorm, Cdplasmanorm, Clapacknorm, Rnorm;
    double eps, result;
    int MB = dcCfinal->super.mb;
    int NB = dcCfinal->super.nb;
    int LDA = Am;
    int LDC = M;
    int rank  = dcCfinal->super.super.myrank;

    eps = LAPACKE_dlamch_work('e');

    PASTE_CODE_ALLOCATE_MATRIX(dcA, 1,
        parsec_matrix_block_cyclic, (&dcA, PARSEC_MATRIX_COMPLEX_DOUBLE, PARSEC_MATRIX_LAPACK,
                               rank, MB, NB, LDA, An, 0, 0,
                               Am, An, 1, 1, 1, 1, 0, 0));
    PASTE_CODE_ALLOCATE_MATRIX(dcC, 1,
        parsec_matrix_block_cyclic, (&dcC, PARSEC_MATRIX_COMPLEX_DOUBLE, PARSEC_MATRIX_LAPACK,
                               rank, MB, NB, LDC, N, 0, 0,
                               M, N, 1, 1, 1, 1, 0, 0));

    dplasma_zplrnt( parsec, 0, (parsec_tiled_matrix_t *)&dcA, Aseed);
    dplasma_zplrnt( parsec, 0, (parsec_tiled_matrix_t *)&dcC, Cseed );

    Anorm        = dplasma_zlange( parsec, dplasmaInfNorm, (parsec_tiled_matrix_t*)&dcA );
    Cinitnorm    = dplasma_zlansy( parsec, dplasmaInfNorm, uplo, (parsec_tiled_matrix_t*)&dcC     );
    Cdplasmanorm = dplasma_zlansy( parsec, dplasmaInfNorm, uplo, (parsec_tiled_matrix_t*)dcCfinal );

    if ( rank == 0 ) {
        cblas_zsyrk(CblasColMajor,
                    (CBLAS_UPLO)uplo, (CBLAS_TRANSPOSE)trans,
                    N, (trans == dplasmaNoTrans) ? An : Am,
                    CBLAS_SADDR(alpha), dcA.mat, LDA,
                    CBLAS_SADDR(beta),  dcC.mat, LDC);
    }

    Clapacknorm = dplasma_zlansy( parsec, dplasmaInfNorm, uplo, (parsec_tiled_matrix_t*)&dcC );

    dplasma_ztradd( parsec, uplo, dplasmaNoTrans,
                    -1.0, (parsec_tiled_matrix_t*)dcCfinal,
                     1.0, (parsec_tiled_matrix_t*)&dcC );

    Rnorm = dplasma_zlansy( parsec, dplasmaMaxNorm, uplo, (parsec_tiled_matrix_t*)&dcC );

    result = Rnorm / (Clapacknorm * max(M,N) * eps);

    if ( rank == 0 ) {
        if ( loud > 2 ) {
            printf("  ||A||_inf = %e, ||C||_inf = %e\n"
                   "  ||lapack(a*A*At+b*C)||_inf = %e, ||dplasma(a*A*At+b*C)||_inf = %e, ||R||_m = %e, res = %e\n",
                   Anorm, Cinitnorm, Clapacknorm, Cdplasmanorm, Rnorm, result);
        }

        if (  isinf(Clapacknorm) || isinf(Cdplasmanorm) ||
              isnan(result) || isinf(result) || (result > 10.0) ) {
            info_solution = 1;
        }
        else {
            info_solution = 0;
        }
    }

#if defined(PARSEC_HAVE_MPI)
    MPI_Bcast(&info_solution, 1, MPI_INT, 0, MPI_COMM_WORLD);
#endif

    parsec_data_free(dcA.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcA);
    parsec_data_free(dcC.mat);
    parsec_tiled_matrix_destroy( (parsec_tiled_matrix_t*)&dcC);

    return info_solution;
}
